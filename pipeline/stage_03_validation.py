from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


class PatchValidator:
    """
    Base class for execution-based patch validation.

    Attributes:
        benchmark_root:
            Root directory of the runnable benchmark repository
            (e.g. the cloned QuixBugs repo). Copied fresh into a
            temp directory for every bug so candidates never step
            on each other.

        candidate_file:
            Path to the `final_candidates_{beam_size}.jsonl` file
            produced by PatchGenerator.process() + .save().

        metadata_file:
            Path to the benchmark's bugline metadata JSONL
            (bugid -> list of hunks), the same file CheckpointEnsemble
            uses as `bugs_metadata_file`.

        output_dir:
            Directory where `save-state/` and the aggregated
            `plausible_candidates_{beam_size}.jsonl` are written.

        beam_size:
            Used only for naming the aggregated output file.

        timeout:
            Per-candidate test timeout, in seconds.

        workers:
            Number of bugs validated concurrently. Candidates within
            a bug are validated sequentially (they share one working
            copy of the source file), but different bugs run in
            parallel threads.

        sleep_between_candidates:
            Delay between candidates for the same bug. The original
            T5APR validators sleep 1s between test runs because
            testing source files back-to-back too fast produced
            inconsistent results (stale bytecode/file-handle races).
    """

    def __init__(
        self,
        benchmark_root: Path,
        candidate_file: Path,
        metadata_file: Path,
        output_dir: Path,
        beam_size: int = 100,
        timeout: int = 60,
        workers: int = 6,
        sleep_between_candidates: float = 1.0,
    ) -> None:
        # Resolved to absolute paths: run_tests() launches pytest (etc.) with
        # cwd set to a temp work directory, so any relative path we hand it
        # as an argument would otherwise be resolved against THAT cwd
        # instead of the one this script started in, silently doubling up
        # (e.g. "out/temp/.../out/temp/...").
        self.benchmark_root = Path(benchmark_root).resolve()
        self.candidate_file = Path(candidate_file).resolve()
        self.metadata_file = Path(metadata_file).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.beam_size = beam_size
        self.timeout = timeout
        self.workers = workers
        self.sleep_between_candidates = sleep_between_candidates

        self.state_dir = self.output_dir / "save-state"
        self.temp_root = self.output_dir / "temp"

    # ---- I/O helpers ----------------------------------------------------

    @staticmethod
    def load_jsonl(path: Path) -> list[dict]:
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e
        return rows

    def load_metadata(self) -> "OrderedDict[str, list[dict]]":
        """
        Metadata is a JSONL of single-key objects: {bugid: [hunks]}.
        """
        meta: "OrderedDict[str, list[dict]]" = OrderedDict()
        for obj in self.load_jsonl(self.metadata_file):
            for bugid, hunks in obj.items():
                meta[bugid] = hunks
        return meta

    def state_complete(self, bugid: str, expected_count: int) -> bool:
        state_path = self.state_dir / f"{bugid}.jsonl"
        if not state_path.exists():
            return False
        try:
            return len(self.load_jsonl(state_path)) == expected_count
        except Exception:
            return False

    # ---- patch application (generic across benchmarks) ------------------

    @staticmethod
    def get_indent(hunk: dict) -> str:
        added_lines = hunk.get("added_lines", "")
        return added_lines[: len(added_lines) - len(added_lines.lstrip(" \t"))]

    def apply_patch(self, source_file: Path, target_file: Path, patch: str, bug_line: int, bug_len: int, indent: str) -> None:
        """
        Reads the ORIGINAL buggy lines from `source_file` and writes
        the patched version to `target_file`, replacing (or, for
        bug_len == 0, inserting at) the buggy line range with
        `patch`. Reading from `source_file` every time -- rather than
        editing `target_file` in place -- is what keeps candidates
        independent of each other.
        """
        with source_file.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        if bug_len == 0:
            lines.insert(bug_line, indent + patch + "\n")
        else:
            lines[bug_line - 1 : (bug_line - 1) + bug_len] = [indent + patch + "\n"]

        with target_file.open("w", encoding="utf-8") as f:
            f.writelines(lines)

    def copy_dataset_files(self, dataset_dir: Path, temp_dataset_dir: Path) -> None:
        shutil.copytree(dataset_dir, temp_dataset_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*"))

    # ---- benchmark-specific hooks (override per benchmark) --------------

    def target_file_for(self, work_dir: Path, bugid: str) -> Path:
        """Path to the buggy source file inside a fresh benchmark copy."""
        raise NotImplementedError

    def run_tests(self, work_dir: Path, bugid: str) -> dict:
        """
        Runs the benchmark's test suite for `bugid` inside `work_dir`.

        Must return a dict with at least:
            status: one of "plausible", "failed_tests", "unparsable",
                     "timeout", "missing_test"
            returncode, timed_out, stdout, stderr, duration_sec
        """
        raise NotImplementedError

    # ---- core validation loop --------------------------------------------

    def validate_bug(self, bugid: str, hunks: list[dict], bug_candidates: list[dict]) -> list[dict]:
        if self.state_complete(bugid, len(bug_candidates)):
            print(f"[VALIDATE] [SKIP] {bugid}: already completed ({len(bug_candidates)} candidates)", flush=True)
            return self.load_jsonl(self.state_dir / f"{bugid}.jsonl")

        if len(hunks) != 1:
            raise ValueError(f"{bugid}: expected 1 hunk, found {len(hunks)} (multi-hunk bugs need a subclass override)")

        hunk = hunks[0]
        bug_line, bug_len = hunk["removed_line_numbers_range"]
        indent = self.get_indent(hunk)

        worker_id = threading.get_ident()
        work_dir = self.temp_root / str(worker_id) / self.benchmark_root.name
        shutil.rmtree(work_dir.parent, ignore_errors=True)
        self.copy_dataset_files(self.benchmark_root, work_dir)

        target_file = self.target_file_for(work_dir, bugid)
        source_file = self.temp_root / str(worker_id) / "sources" / bugid / target_file.name
        source_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target_file, source_file)

        output = []
        for i, original in enumerate(bug_candidates):
            row = copy.deepcopy(original)
            patch = row.get("decoded_sequences", "")
            self.apply_patch(source_file, target_file, patch, bug_line, bug_len, indent)

            result = self.run_tests(work_dir, bugid)
            status = result["status"]

            row["plausible"] = status == "plausible"
            row["parsable"] = status in {"plausible", "failed_tests", "timeout"}
            row["timeout"] = status == "timeout"
            row["validation_time"] = result["duration_sec"]
            output.append(row)

            if self.sleep_between_candidates > 0:
                time.sleep(self.sleep_between_candidates)

            if (i + 1) % 10 == 0 or i + 1 == len(bug_candidates):
                plausible_now = sum(bool(x["plausible"]) for x in output)
                print(f"[VALIDATE] [{bugid}] {i + 1}/{len(bug_candidates)} plausible={plausible_now}", flush=True)

        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / f"{bugid}.jsonl").open("w", encoding="utf-8") as f:
            for row in output:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        shutil.rmtree(work_dir.parent, ignore_errors=True)
        return output

    def run(self) -> Path:
        """
        Executes validation for every bug present in both the
        candidate file and the metadata file, then writes the
        aggregated `plausible_candidates_{beam_size}.jsonl`.
        """
        candidates = self.load_jsonl(self.candidate_file)
        metadata = self.load_metadata()
        bugids = [b for b in metadata if any(c.get("bugid") == b for c in candidates)]
        by_bug = {bugid: [c for c in candidates if c.get("bugid") == bugid] for bugid in bugids}

        print("=" * 60)
        print(f"T5APR PATCH VALIDATION -- {self.benchmark_root.name}")
        print("=" * 60)
        print(f"[VALIDATE] Candidates: {self.candidate_file} ({len(candidates)} rows)")
        print(f"[VALIDATE] Bugs: {len(bugids)}  Workers: {self.workers}  Timeout: {self.timeout}s")

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.temp_root.mkdir(parents=True, exist_ok=True)

        all_results: dict[str, list[dict]] = {}
        lock = threading.Lock()

        def task(bugid: str):
            return bugid, self.validate_bug(bugid, metadata[bugid], by_bug[bugid])

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(task, bugid): bugid for bugid in bugids}
            for future in as_completed(futures):
                bugid = futures[future]
                try:
                    bid, rows = future.result()
                    with lock:
                        all_results[bid] = rows
                except Exception as e:
                    print(f"[VALIDATE] [ERROR] {bugid}: {type(e).__name__}: {e}", flush=True)
                    raise

        result_by_key = {}
        for rows in all_results.values():
            for row in rows:
                key = (row.get("bugid"), row.get("hunk"), row.get("checkpoint"), row.get("decoded_sequences"))
                result_by_key[key] = row

        # Reassemble in the original candidate-file order.
        final_rows = []
        for row in candidates:
            if row.get("bugid") not in by_bug:
                continue
            key = (row.get("bugid"), row.get("hunk"), row.get("checkpoint"), row.get("decoded_sequences"))
            if key in result_by_key:
                final_rows.append(result_by_key[key])

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"plausible_candidates_{self.beam_size}.jsonl"
        with output_path.open("w", encoding="utf-8") as f:
            for row in final_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        shutil.rmtree(self.temp_root, ignore_errors=True)

        print(f"[VALIDATE] Wrote: {output_path} ({len(final_rows)} rows)")
        return output_path


class QuixBugsPythonValidator(PatchValidator):
    """
    Execution validation for QuixBugs-Python: runs each bug's pytest
    test case against the patched program.

    pytest returncode meaning (used to classify each candidate):
        0  -> tests passed             -> "plausible"
        2  -> pytest usage/collection
              error (patch didn't
              even parse)              -> "unparsable"
        else (usually 1, tests failed) -> "failed_tests"
    """

    def target_file_for(self, work_dir: Path, bugid: str) -> Path:
        return work_dir / "python_programs" / f"{bugid}.py"

    def run_tests(self, work_dir: Path, bugid: str) -> dict:
        test_file = work_dir / "python_testcases" / f"test_{bugid}.py"
        if not test_file.exists():
            return {
                "status": "missing_test",
                "returncode": None,
                "timed_out": False,
                "stdout": "",
                "stderr": f"Test file not found: {test_file}",
                "duration_sec": 0.0,
            }

        start = time.perf_counter()
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-x", str(test_file)],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            duration = time.perf_counter() - start
            if result.returncode == 0:
                status = "plausible"
            elif result.returncode == 2:
                status = "unparsable"
            else:
                status = "failed_tests"
            return {
                "status": status,
                "returncode": result.returncode,
                "timed_out": False,
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:],
                "duration_sec": round(duration, 3),
            }
        except subprocess.TimeoutExpired as e:
            duration = time.perf_counter() - start
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return {
                "status": "timeout",
                "returncode": None,
                "timed_out": True,
                "stdout": out[-4000:],
                "stderr": err[-4000:],
                "duration_sec": round(duration, 3),
            }


class QuixBugsJavaValidator(PatchValidator):
    """
    Execution validation for QuixBugs-Java using the benchmark's JUnit tests.

    QuixBugs stores buggy Java programs in java_programs/ and JUnit test
    classes in java_testcases/junit/. The official benchmark exposes the
    Gradle `test` task for buggy programs and supports selecting one test
    class with `--tests`.
    """

    def target_file_for(self, work_dir: Path, bugid: str) -> Path:
        """Locate the Java source file for a bug, tolerating case differences."""
        programs_dir = work_dir / "java_programs"
        if not programs_dir.exists():
            raise FileNotFoundError(f"Missing Java programs directory: {programs_dir}")

        # The QuixBugs Java files are conventionally uppercase, while
        # generated bug IDs may be lowercase. Try common names first.
        for stem in (bugid, bugid.upper(), bugid.lower()):
            candidate = programs_dir / f"{stem}.java"
            if candidate.exists():
                return candidate

        # Final fallback: case-insensitive filename match.
        bugid_lower = bugid.lower()
        matches = [
            path
            for path in programs_dir.glob("*.java")
            if path.stem.lower() == bugid_lower
        ]
        if matches:
            return matches[0]

        raise FileNotFoundError(
            f"Could not locate Java source for bug {bugid} under {programs_dir}"
        )

    @staticmethod
    def _gradle_command(work_dir: Path) -> list[str]:
        """Prefer the repository's Gradle wrapper, otherwise system Gradle."""
        wrapper = work_dir / "gradlew.bat"
        if wrapper.exists():
            return [str(wrapper)]

        if shutil.which("gradle"):
            return ["gradle"]

        if shutil.which("gradle.bat"):
            return ["gradle.bat"]

        raise FileNotFoundError(
            "Gradle was not found. Install Gradle or add it to PATH "
            "before running QuixBugs-Java validation."
        )

    @staticmethod
    def _looks_like_compile_failure(output: str) -> bool:
        """Detect common Java/Gradle compilation failures."""
        lowered = output.lower()
        compile_markers = (
            "compilation failed",
            ":compilejava failed",
            ":compiletestjava failed",
            "execution failed for task ':compilejava'",
            "execution failed for task ':compiletestjava'",
            "cannot find symbol",
            "illegal start of",
            "reached end of file while parsing",
            "';' expected",
            "')' expected",
            "class, interface, or enum expected",
        )
        return any(marker in lowered for marker in compile_markers)

    def run_tests(self, work_dir: Path, bugid: str) -> dict:
        test_dir = work_dir / "java_testcases" / "junit"
        if not test_dir.exists():
            return {
                "status": "missing_test",
                "returncode": None,
                "timed_out": False,
                "stdout": "",
                "stderr": f"JUnit directory not found: {test_dir}",
                "duration_sec": 0.0,
            }

        test_class = f"{bugid.upper()}_TEST"
        test_files = [
            path for path in test_dir.glob("*.java")
            if path.stem.upper() == test_class
        ]

        if not test_files:
            return {
                "status": "missing_test",
                "returncode": None,
                "timed_out": False,
                "stdout": "",
                "stderr": f"JUnit test class not found: {test_dir / (test_class + '.java')}",
                "duration_sec": 0.0,
            }

        command = self._gradle_command(work_dir) + [
            "test",
            "--tests",
            test_class,
            "--no-daemon",
            "--console=plain",
        ]

        start = time.perf_counter()
        try:
            result = subprocess.run(
                command,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            duration = time.perf_counter() - start
            combined = (result.stdout or "") + "\n" + (result.stderr or "")

            if result.returncode == 0:
                status = "plausible"
            elif self._looks_like_compile_failure(combined):
                status = "unparsable"
            else:
                status = "failed_tests"

            return {
                "status": status,
                "returncode": result.returncode,
                "timed_out": False,
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:],
                "duration_sec": round(duration, 3),
            }
        except subprocess.TimeoutExpired as e:
            duration = time.perf_counter() - start
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return {
                "status": "timeout",
                "returncode": None,
                "timed_out": True,
                "stdout": out[-4000:],
                "stderr": err[-4000:],
                "duration_sec": round(duration, 3),
            }

class BearsValidator(PatchValidator):
    """
    Execution validation for Bears using the official Bears scripts inside
    the verified Java 8 / Maven 3.6.3 Docker image.

    Bears stores each bug as a Git branch. We therefore cannot use the base
    validator's host-side copy strategy: the official checkout script needs
    the full Git repository and the historical bug branch. A single Docker
    container is used for the whole validation run so Maven's dependency
    cache and the cloned Bears repository are reused across bugs.

    Candidate validation sequence:

        apply candidate -> compile -> run bug-triggering tests ->
        run full regression suite

    A candidate is plausible only when compilation succeeds, the known
    bug-triggering tests pass, and the complete Maven test run passes.
    """

    DOCKER_IMAGE = "t5apr-bears-java8"

    def load_branch_map(self) -> dict[str, str]:
        """Load the local Bears bugId -> bugBranch mapping."""
        path = self.benchmark_root / "scripts" / "data" / "bug_id_and_branch.json"
        if not path.exists():
            raise FileNotFoundError(f"Bears bug-branch metadata not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
        return {
            str(row["bugId"]): str(row["bugBranch"])
            for row in rows
            if row.get("bugId") and row.get("bugBranch")
        }

    def run(self) -> Path:
        """
        Validate Bears in one long-lived Docker container.

        The container receives one JSON input file per incomplete bug and
        writes the normal save-state/<bugid>.jsonl files back through a
        bind mount. Keeping one container alive avoids repeatedly cloning
        the benchmark and, importantly, reuses Maven's ~/.m2 cache across
        all 118 Bears bugs.
        """
        candidates = self.load_jsonl(self.candidate_file)
        metadata = self.load_metadata()
        branch_map = self.load_branch_map()

        bugids = [
            bugid for bugid in metadata
            if any(c.get("bugid") == bugid for c in candidates)
        ]
        by_bug = {
            bugid: [c for c in candidates if c.get("bugid") == bugid]
            for bugid in bugids
        }

        print("=" * 60)
        print("T5APR PATCH VALIDATION -- Bears (Docker / Java 8)")
        print("=" * 60)
        print(f"[VALIDATE] Candidates: {self.candidate_file} ({len(candidates)} rows)")
        print(f"[VALIDATE] Bugs: {len(bugids)}  Workers: 1  Candidate timeout: {self.timeout}s")
        print(f"[VALIDATE] Docker image: {self.DOCKER_IMAGE}")

        if not shutil.which("docker"):
            raise FileNotFoundError("Docker CLI was not found on PATH.")

        self.state_dir.mkdir(parents=True, exist_ok=True)
        io_root = self.output_dir / ".bears_docker"
        input_root = io_root / "input"
        shutil.rmtree(input_root, ignore_errors=True)
        input_root.mkdir(parents=True, exist_ok=True)

        completed: dict[str, list[dict]] = {}
        pending = []

        for bugid in bugids:
            rows = by_bug[bugid]
            if self.state_complete(bugid, len(rows)):
                completed[bugid] = self.load_jsonl(self.state_dir / f"{bugid}.jsonl")
                print(f"[VALIDATE] [SKIP] {bugid}: already completed ({len(rows)} candidates)", flush=True)
                continue

            branch = branch_map.get(bugid)
            if not branch:
                raise KeyError(f"No Bears branch mapping found for {bugid}")

            payload = {
                "bugid": bugid,
                "bug_branch": branch,
                "hunks": metadata[bugid],
                "candidates": rows,
            }
            (input_root / f"{bugid}.json").write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
            pending.append(bugid)

        if pending:
            command = [
                "docker", "run", "--rm", "-i",
                "-v", f"{self.benchmark_root}:/bears-source:ro",
                "-v", f"{input_root}:/io/input:ro",
                "-v", f"{self.state_dir}:/io/state",
                self.DOCKER_IMAGE,
                "python3", "-u", "-",
                str(self.timeout),
                str(self.sleep_between_candidates),
            ]

            print(f"[VALIDATE] Starting Docker validator for {len(pending)} bug(s)...", flush=True)
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            try:
                assert process.stdin is not None
                process.stdin.write(self.CONTAINER_SCRIPT)
                process.stdin.close()

                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)

                returncode = process.wait()
            except BaseException:
                process.kill()
                process.wait()
                raise

            if returncode != 0:
                raise RuntimeError(
                    f"Bears Docker validator exited with code {returncode}. "
                    f"Completed bug states remain in {self.state_dir}."
                )

        result_by_key = {}
        for bugid in bugids:
            state_path = self.state_dir / f"{bugid}.jsonl"
            if not state_path.exists():
                raise RuntimeError(f"Missing Bears state file after validation: {state_path}")
            rows = self.load_jsonl(state_path)
            if len(rows) != len(by_bug[bugid]):
                raise RuntimeError(
                    f"Incomplete Bears state for {bugid}: "
                    f"expected {len(by_bug[bugid])}, found {len(rows)}"
                )
            completed[bugid] = rows
            for row in rows:
                key = (
                    row.get("bugid"),
                    row.get("hunk"),
                    row.get("checkpoint"),
                    row.get("decoded_sequences"),
                )
                result_by_key[key] = row

        final_rows = []
        for row in candidates:
            if row.get("bugid") not in completed:
                continue
            key = (
                row.get("bugid"),
                row.get("hunk"),
                row.get("checkpoint"),
                row.get("decoded_sequences"),
            )
            if key in result_by_key:
                final_rows.append(result_by_key[key])

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"plausible_candidates_{self.beam_size}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for row in final_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        shutil.rmtree(io_root, ignore_errors=True)
        print(f"[VALIDATE] Wrote: {output_path} ({len(final_rows)} rows)")
        return output_path

    # Keep the Docker-side runner here so all benchmark-specific validation
    # remains in this one canonical validation module.
    CONTAINER_SCRIPT = r"""
            import copy
            import json
            import shutil
            import subprocess
            import sys
            import time
            from pathlib import Path

            INPUT_ROOT = Path('/io/input')
            STATE_ROOT = Path('/io/state')
            SOURCE_REPO = Path('/bears-source')
            REPO = Path('/tmp/t5apr-bears-repo')
            WORKSPACE_ROOT = Path('/tmp/t5apr-bears-workspace')
            BASELINE_ROOT = Path('/tmp/t5apr-bears-baseline')
            TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 60
            SLEEP_BETWEEN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

            MAVEN_FLAGS = [
                '-V', '-B',
                '-Denforcer.skip=true',
                '-Dcheckstyle.skip=true',
                '-Dcobertura.skip=true',
                '-DskipITs=true',
                '-Drat.skip=true',
                '-Dlicense.skip=true',
                '-Dfindbugs.skip=true',
                '-Dgpg.skip=true',
                '-Dskip.npm=true',
                '-Dskip.gulp=true',
                '-Dskip.bower=true',
            ]


            def run_command(command, cwd=None, timeout=TIMEOUT):
                start = time.perf_counter()
                try:
                    result = subprocess.run(
                        command,
                        cwd=str(cwd) if cwd else None,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    return {
                        'returncode': result.returncode,
                        'timed_out': False,
                        'duration_sec': round(time.perf_counter() - start, 3),
                        'stdout': (result.stdout or '')[-4000:],
                        'stderr': (result.stderr or '')[-4000:],
                    }
                except subprocess.TimeoutExpired as exc:
                    out = exc.stdout.decode(errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
                    err = exc.stderr.decode(errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
                    return {
                        'returncode': None,
                        'timed_out': True,
                        'duration_sec': round(time.perf_counter() - start, 3),
                        'stdout': out[-4000:],
                        'stderr': err[-4000:],
                    }


            def apply_patch(source_path, target_path, patch, bug_line, bug_len, indent):
                lines = source_path.read_text(encoding='utf-8').splitlines(keepends=True)
                if bug_len == 0:
                    lines.insert(bug_line, indent + patch + '\n')
                else:
                    lines[bug_line - 1:(bug_line - 1) + bug_len] = [indent + patch + '\n']
                target_path.write_text(''.join(lines), encoding='utf-8')


            def get_indent(hunk):
                added = hunk.get('added_lines', '')
                return added[:len(added) - len(added.lstrip(' \t'))]


            def load_bears_json(bug_dir):
                direct = bug_dir / 'bears.json'
                if direct.exists():
                    return json.loads(direct.read_text(encoding='utf-8'))
                matches = list(bug_dir.rglob('bears.json'))
                if not matches:
                    raise FileNotFoundError(f'bears.json not found under {bug_dir}')
                return json.loads(matches[0].read_text(encoding='utf-8'))


            def project_root_for(bug_dir, bears_json):
                reproduction = bears_json.get('reproductionBuggyBuild', {})
                builds = bears_json.get('builds', {})
                buggy_build = builds.get('buggyBuild', {})
                pom_path = reproduction.get('projectRootPomPath')
                buggy_build_id = str(buggy_build.get('id', ''))

                if not pom_path or not buggy_build_id:
                    return bug_dir

                suffix = pom_path.partition(buggy_build_id)[2]
                suffix = suffix.replace('/pom.xml', '')
                suffix = suffix.replace('\\pom.xml', '')
                suffix = suffix.replace('/', '', 1)
                return bug_dir / (Path(suffix) if suffix else Path())


            def trigger_selectors(bears_json):
                tests = bears_json.get('tests', {})
                selectors = []

                for failure in tests.get('failureDetails', []) or []:
                    test_class = failure.get('testClass')
                    test_method = failure.get('testMethod')
                    if test_class and test_method:
                        selectors.append(f'{test_class}#{test_method}')
                    elif test_class:
                        selectors.append(test_class)

                if not selectors:
                    for failure_class in tests.get('failingClasses', []) or []:
                        test_class = failure_class.get('testClass')
                        if test_class:
                            selectors.append(test_class)

                return list(dict.fromkeys(selectors))


            def compile_bug(bugid, workspace, timeout=TIMEOUT):
                result = run_command(
                    [sys.executable, 'scripts/compile_bug.py', '--bugId', bugid, '--workspace', str(workspace)],
                    cwd=REPO,
                    timeout=timeout,
                )
                if result['timed_out']:
                    return 'timeout', result
                if result['returncode'] != 0:
                    return 'unparsable', result
                return 'compiled', result


            def run_trigger_tests(project_root, selectors):
                if not selectors:
                    return 'unavailable', {
                        'returncode': 0,
                        'timed_out': False,
                        'duration_sec': 0.0,
                        'stdout': 'No failing test metadata was available; trigger-test phase skipped.',
                        'stderr': '',
                    }

                selector_arg = '-Dtest=' + ','.join(selectors)
                result = run_command(['mvn', 'test', selector_arg, *MAVEN_FLAGS], cwd=project_root, timeout=TIMEOUT)
                if result['timed_out']:
                    return 'timeout', result
                if result['returncode'] != 0:
                    return 'failed_tests', result
                return 'passed', result


            def run_full_tests(bugid, workspace):
                result = run_command(
                    [sys.executable, 'scripts/run_tests_bug.py', '--bugId', bugid, '--workspace', str(workspace)],
                    cwd=REPO,
                    timeout=TIMEOUT,
                )
                if result['timed_out']:
                    return 'timeout', result
                if result['returncode'] != 0:
                    return 'failed_tests', result
                return 'passed', result


            def ensure_repo():
                if REPO.exists():
                    shutil.rmtree(REPO, ignore_errors=True)
                result = run_command(['git', 'clone', str(SOURCE_REPO), str(REPO)], timeout=max(TIMEOUT, 120))
                if result['returncode'] != 0:
                    raise RuntimeError(f'Could not clone Bears repository: {result}')


            def fetch_branch(branch):
                refspec = f'refs/remotes/origin/{branch}:refs/heads/{branch}'
                result = run_command(['git', 'fetch', str(SOURCE_REPO), refspec], cwd=REPO, timeout=max(TIMEOUT, 120))
                if result['returncode'] != 0:
                    raise RuntimeError(f'Could not fetch Bears branch {branch}: {result["stderr"]}')


            def checkout_bug(bugid):
                bug_workspace = WORKSPACE_ROOT / bugid
                shutil.rmtree(bug_workspace, ignore_errors=True)
                result = run_command(
                    [sys.executable, 'scripts/checkout_bug.py', '--bugId', bugid, '--workspace', str(WORKSPACE_ROOT)],
                    cwd=REPO,
                    timeout=max(TIMEOUT, 120),
                )
                if result['returncode'] != 0:
                    raise RuntimeError(f'checkout_bug.py failed for {bugid}: {result["stderr"]}\n{result["stdout"]}')
                if not bug_workspace.exists():
                    raise RuntimeError(f'Bears workspace was not created: {bug_workspace}')
                return bug_workspace


            def validate_bug(payload):
                bugid = payload['bugid']
                branch = payload['bug_branch']
                hunks = payload['hunks']
                candidates = payload['candidates']

                print(f'[BEARS] {bugid}: fetch {branch}', flush=True)
                fetch_branch(branch)
                bug_dir = checkout_bug(bugid)
                bears_json = load_bears_json(bug_dir)
                selectors = trigger_selectors(bears_json)
                project_root = project_root_for(bug_dir, bears_json)
                if not project_root.exists():
                    raise FileNotFoundError(f'Project root does not exist for {bugid}: {project_root}')

                baseline_bug_root = BASELINE_ROOT / bugid
                shutil.rmtree(baseline_bug_root, ignore_errors=True)
                baseline_bug_root.mkdir(parents=True, exist_ok=True)

                baseline_files = {}
                for hunk in hunks:
                    source_rel = Path(str(hunk['source_path']).replace('\\', '/'))
                    if source_rel.is_absolute() or '..' in source_rel.parts:
                        raise ValueError(f'Unsafe Bears source path for {bugid}: {source_rel}')
                    source_path = bug_dir / source_rel
                    if not source_path.exists():
                        raise FileNotFoundError(f'Source file not found for {bugid}: {source_path}')
                    baseline_path = baseline_bug_root / source_rel
                    baseline_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_path, baseline_path)
                    baseline_files[str(source_rel)] = baseline_path

                setup_status, setup_result = compile_bug(bugid, WORKSPACE_ROOT, timeout=max(TIMEOUT, 300))
                if setup_status != 'compiled':
                    reason = 'baseline_compile_timeout' if setup_status == 'timeout' else 'baseline_compile_failed'
                    rows_out = []
                    for original in candidates:
                        row = copy.deepcopy(original)
                        row['plausible'] = False
                        row['parsable'] = False
                        row['timeout'] = setup_status == 'timeout'
                        row['validation_time'] = round(setup_result.get('duration_sec', 0.0), 3)
                        row['validation_status'] = reason
                        row['validation_stdout'] = setup_result.get('stdout', '')[-4000:]
                        row['validation_stderr'] = setup_result.get('stderr', '')[-4000:]
                        rows_out.append(row)
                    state_path = STATE_ROOT / f'{bugid}.jsonl'
                    state_path.parent.mkdir(parents=True, exist_ok=True)
                    with state_path.open('w', encoding='utf-8') as handle:
                        for row in rows_out:
                            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    print(f'[BEARS] {bugid}: baseline compile unavailable ({reason}); saved non-plausible candidate states', flush=True)
                    return

                rows_out = []
                for index, original in enumerate(candidates, 1):
                    row = copy.deepcopy(original)
                    start_time = time.perf_counter()
                    patch = str(row.get('decoded_sequences') or '')

                    try:
                        hunk_value = row.get('hunk')
                        hunk_index = int(hunk_value)
                        if hunk_index < 0 or hunk_index >= len(hunks):
                            raise ValueError(f'hunk index {hunk_value} outside metadata range 0..{len(hunks)-1}')

                        hunk = hunks[hunk_index]
                        source_rel = Path(str(hunk['source_path']).replace('\\', '/'))
                        target = bug_dir / source_rel
                        baseline = baseline_files[str(source_rel)]
                        shutil.copyfile(baseline, target)

                        bug_line, bug_len = hunk['removed_line_numbers_range']
                        indent = get_indent(hunk)
                        apply_patch(baseline, target, patch, int(bug_line), int(bug_len), indent)

                        compile_status, compile_result = compile_bug(bugid, WORKSPACE_ROOT, timeout=TIMEOUT)
                        if compile_status == 'timeout':
                            status = 'timeout'
                            final_result = compile_result
                        elif compile_status != 'compiled':
                            status = 'unparsable'
                            final_result = compile_result
                        else:
                            trigger_status, trigger_result = run_trigger_tests(project_root, selectors)
                            if trigger_status == 'timeout':
                                status = 'timeout'
                                final_result = trigger_result
                            elif trigger_status not in {'passed', 'unavailable'}:
                                status = 'failed_tests'
                                final_result = trigger_result
                            else:
                                full_status, full_result = run_full_tests(bugid, WORKSPACE_ROOT)
                                status = full_status
                                final_result = full_result

                    except Exception as exc:
                        status = 'validation_error'
                        final_result = {
                            'returncode': None,
                            'timed_out': False,
                            'duration_sec': 0.0,
                            'stdout': '',
                            'stderr': f'{type(exc).__name__}: {exc}',
                        }

                    row['plausible'] = status == 'passed'
                    row['parsable'] = status in {'passed', 'failed_tests'}
                    row['timeout'] = status == 'timeout'
                    row['validation_time'] = round(time.perf_counter() - start_time, 3)
                    row['validation_status'] = status
                    row['validation_stdout'] = final_result.get('stdout', '')[-4000:]
                    row['validation_stderr'] = final_result.get('stderr', '')[-4000:]
                    rows_out.append(row)

                    print(
                        f'[BEARS] [{bugid}] {index}/{len(candidates)} status={status} plausible={row["plausible"]}',
                        flush=True,
                    )

                    # Restore the buggy source for the next candidate.
                    for rel_string, baseline in baseline_files.items():
                        shutil.copyfile(baseline, bug_dir / Path(rel_string))

                    if SLEEP_BETWEEN > 0 and index != len(candidates):
                        time.sleep(SLEEP_BETWEEN)

                state_path = STATE_ROOT / f'{bugid}.jsonl'
                state_path.parent.mkdir(parents=True, exist_ok=True)
                with state_path.open('w', encoding='utf-8') as handle:
                    for row in rows_out:
                        handle.write(json.dumps(row, ensure_ascii=False) + '\n')

                print(f'[BEARS] COMPLETED {bugid}: wrote {state_path}', flush=True)


            def main():
                STATE_ROOT.mkdir(parents=True, exist_ok=True)
                WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
                ensure_repo()

                inputs = sorted(INPUT_ROOT.glob('*.json'), key=lambda p: p.name)
                print(f'[BEARS] Input bugs: {len(inputs)}', flush=True)
                for input_file in inputs:
                    payload = json.loads(input_file.read_text(encoding='utf-8'))
                    bugid = payload['bugid']
                    state_path = STATE_ROOT / f'{bugid}.jsonl'
                    if state_path.exists():
                        print(f'[BEARS] SKIP {bugid}: state file already exists', flush=True)
                        continue
                    validate_bug(payload)


            if __name__ == '__main__':
                main()
            """


# Single validation registry used by main.py.
# All benchmark-specific behavior stays in this file; the generic
# PatchValidator handles the common candidate application, execution,
# resumable state, and aggregation logic.
VALIDATORS: dict[str, type[PatchValidator]] = {
    "QuixBugs-Python": QuixBugsPythonValidator,
    "QuixBugs-Java": QuixBugsJavaValidator,
    "Bears": BearsValidator,
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="T5APR patch validation")
    parser.add_argument("--benchmark", choices=list(VALIDATORS.keys()), default="QuixBugs-Python")
    parser.add_argument("--benchmark-root", type=Path, required=True, help="Path to the cloned/runnable benchmark repo")
    parser.add_argument("--candidate-file", type=Path, required=True)
    parser.add_argument("--metadata-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--beam-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sleep-between-candidates", type=float, default=1.0)
    args = parser.parse_args()

    validator_cls = VALIDATORS[args.benchmark]
    validator = validator_cls(
        benchmark_root=args.benchmark_root,
        candidate_file=args.candidate_file,
        metadata_file=args.metadata_file,
        output_dir=args.output_dir,
        beam_size=args.beam_size,
        timeout=args.timeout,
        workers=args.workers,
        sleep_between_candidates=args.sleep_between_candidates,
    )
    validator.run()