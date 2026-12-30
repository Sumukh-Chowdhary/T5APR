"""Evaluate the 2-stage Hybrid APR Cascade & sweep tau Pareto frontier.

Reuses cached Stage 1 (Config D: Slicing + DPO v2) results, runs Qwen2.5-Coder-1.5B-Instruct
once per bug (caching to results/cache/qwen15b_<benchmark>.jsonl), and sweeps
tau in [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 1.0] on CPU.
"""

from __future__ import annotations

import ast
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import tree_sitter
import tree_sitter_java
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import BENCHMARKS
from pipeline.context_slicer import slice_context
from pipeline.hybrid_cascade import QwenStage2Repairer, compute_stage1_uncertainty
from pipeline.interactive_repair import (
    PatchCandidate,
    PipelineTrace,
    apply_line_patch,
    filter_valid_candidates,
    has_python_arity_mismatch,
    is_java_syntax_valid,
    load_benchmark_bugs,
)

RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = RESULTS_ROOT / "cache"
ALL_BENCHMARKS = ["QuixBugs-Python", "QuixBugs-Java", "Bears"]
TAUS = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 1.0]


def _norm(text: str) -> str:
    return " ".join(text.split())


def is_python_syntax_valid(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def load_ablation_v2_config_d(benchmark: str) -> dict[str, dict]:
    path = RESULTS_ROOT / f"ablation_v2_{benchmark}.csv"
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["config"] == "Config D (Slicing + DPO v2)":
                rows[row["bug_id"]] = row
    return rows


def load_baseline_5ckpt_top1(benchmark: str) -> tuple[int, float, int]:
    path = RESULTS_ROOT / "paper_final_table.csv"
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["benchmark"] == benchmark and row["configuration"] == "Baseline 5-Ckpt (Exact Match)":
                return int(row["top1"]), float(row["syntax_valid_pct"]), int(row["bugs"])
    return 0, 0.0, 0


def load_stage1_cached_details(
    benchmark: str,
    bugs: dict[str, dict[str, str]],
    bug_ids: list[str],
    t5_tokenizer,
) -> dict[str, dict]:
    """Reconstruct Stage 1 surviving candidates, trace, and uncertainty U(x) from cache."""
    cache_file = CACHE_ROOT / f"{benchmark}_slice_dpo_checkpoint-290500.jsonl"
    raw_cache: dict[str, dict] = {}
    with open(cache_file, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            raw_cache[row["bug_id"]] = row

    v2_rows = load_ablation_v2_config_d(benchmark)
    details: dict[str, dict] = {}

    for bid in bug_ids:
        bug = bugs[bid]
        lines = bug["code"].splitlines()
        bline_num = int(bug["buggy_line_num"])
        orig_line = lines[bline_num - 1] if 1 <= bline_num <= len(lines) else ""
        orig_norm = _norm(orig_line)
        lang = bug["language"]

        entry = raw_cache[bid]
        cands: list[PatchCandidate] = []
        seen: set[str] = set()
        for rank, (seq, score) in enumerate(zip(entry["candidates"], entry["scores"])):
            patch_str = seq.strip()
            p_norm = _norm(patch_str)
            if p_norm == orig_norm or p_norm in seen:
                continue
            seen.add(p_norm)
            patched_prog = apply_line_patch(lines, bline_num - 1, patch_str)
            syn_ok = (
                is_python_syntax_valid(patched_prog)
                if lang == "Python"
                else is_java_syntax_valid(patched_prog)
            )
            cands.append(
                PatchCandidate(
                    line_number=bline_num,
                    original_line=orig_line,
                    patched_line=patch_str,
                    patched_program=patched_prog,
                    score=float(score),
                    checkpoint="checkpoint-290500",
                    rank_in_line=rank,
                    syntax_valid=syn_ok,
                )
            )

        raw_toks = len(t5_tokenizer.encode(" ".join(bug["code"].split()), truncation=False, add_special_tokens=False))
        sliced_code = slice_context(bug["code"], bline_num, lang, max_tokens=450, tokenizer=t5_tokenizer)
        final_toks = len(t5_tokenizer.encode(" ".join(sliced_code.split()), truncation=False, add_special_tokens=False))

        trace = PipelineTrace(
            raw_token_count=raw_toks,
            final_token_count=final_toks,
            slicing_applied=(final_toks < raw_toks),
            total_generated=len(cands),
            surviving_count=len(cands),
        )
        surviving = filter_valid_candidates(cands, lang, trace=trace)
        u = compute_stage1_uncertainty(surviving, trace)

        v2 = v2_rows[bid]
        details[bid] = {
            "top_patch": surviving[0].patched_line if surviving else "",
            "uncertainty": u,
            "top1_fix": int(v2["top1_fix"]),
            "syntax_valid_rate": float(v2["syntax_valid_rate"]),
            "latency_sec": float(v2["latency_sec"]),
        }

    return details


def generate_qwen_stage2_cached(
    qwen: QwenStage2Repairer,
    benchmark: str,
    bugs: dict[str, dict[str, str]],
    bug_ids: list[str],
    s1_details: dict[str, dict],
) -> dict[str, dict]:
    """Run Qwen2.5-Coder-1.5B-Instruct once per bug with JSONL caching."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_ROOT / f"qwen15b_{benchmark}.jsonl"

    cached: dict[str, dict] = {}
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    cached[row["bug_id"]] = row
        if all(bid in cached for bid in bug_ids):
            print(f"[QWEN CACHE] Reusing {cache_file.name}", flush=True)
            return cached

    t0 = time.perf_counter()
    for idx, bid in enumerate(bug_ids, start=1):
        if bid in cached:
            continue
        bug = bugs[bid]
        bline_num = int(bug["buggy_line_num"])
        s1_top = s1_details[bid]["top_patch"]
        repaired_code, _, dt = qwen.repair(
            full_code=bug["code"],
            language=bug["language"],
            buggy_line_number=bline_num,
            stage1_top_patch=s1_top,
            max_new_tokens=512,
            include_explanation=False,
        )
        cached[bid] = {
            "bug_id": bid,
            "repaired_code": repaired_code,
            "latency_sec": round(dt, 4),
        }
        if idx % 10 == 0 or idx == len(bug_ids):
            print(
                f"[QWEN GEN] {benchmark} | {idx}/{len(bug_ids)} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    with open(cache_file, "w", encoding="utf-8") as fh:
        for bid in bug_ids:
            fh.write(json.dumps(cached[bid], ensure_ascii=False) + "\n")

    return cached


def run_quixbugs_python_func_test(
    work_dir: Path,
    bug_id: str,
    repaired_func: str,
    timeout: float = 2.0,
) -> bool:
    """Replace the target function in QuixBugs python_programs/<bug_id>.py and run pytest."""
    target_file = work_dir / "python_programs" / f"{bug_id}.py"
    test_file = work_dir / "python_testcases" / f"test_{bug_id}.py"
    if not target_file.exists() or not test_file.exists():
        return False
    if not is_python_syntax_valid(repaired_func):
        return False

    orig_text = target_file.read_text(encoding="utf-8")
    try:
        tree = ast.parse(orig_text)
        func_node = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == bug_id),
            None,
        )
        orig_lines = orig_text.splitlines(keepends=True)
        if func_node is not None and func_node.end_lineno is not None:
            new_lines = (
                orig_lines[: func_node.lineno - 1]
                + [repaired_func.rstrip() + "\n"]
                + orig_lines[func_node.end_lineno :]
            )
            target_file.write_text("".join(new_lines), encoding="utf-8")
        else:
            target_file.write_text(repaired_func.rstrip() + "\n", encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-x", str(test_file)],
            cwd=str(work_dir),
            capture_output=True,
            timeout=timeout,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        target_file.write_text(orig_text, encoding="utf-8")


def evaluate_qwen_outputs(
    benchmark: str,
    bugs: dict[str, dict[str, str]],
    bug_ids: list[str],
    qwen_outputs: dict[str, dict],
) -> dict[str, dict]:
    """Evaluate Stage 2 Qwen outputs for syntax validity and Top-1 fix."""
    qb_work_tmp: tempfile.TemporaryDirectory | None = None
    qb_work_dir: Path | None = None
    if benchmark == "QuixBugs-Python":
        bench_root = BENCHMARKS["QuixBugs-Python"].benchmark_root
        if bench_root.exists():
            qb_work_tmp = tempfile.TemporaryDirectory()
            qb_work_dir = Path(qb_work_tmp.name) / "QuixBugs"
            shutil.copytree(
                bench_root,
                qb_work_dir,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(".*"),
            )

    evals: dict[str, dict] = {}
    try:
        for bid in bug_ids:
            bug = bugs[bid]
            lang = bug["language"]
            q_code = qwen_outputs[bid]["repaired_code"]
            dt = float(qwen_outputs[bid]["latency_sec"])

            if lang == "Python":
                syn_ok = is_python_syntax_valid(q_code)
                if qb_work_dir is not None:
                    fixed = run_quixbugs_python_func_test(qb_work_dir, bid, q_code, timeout=2.0)
                else:
                    lines = bug["code"].splitlines()
                    gt_prog = apply_line_patch(lines, int(bug["buggy_line_num"]) - 1, bug["added_lines"])
                    fixed = _norm(q_code) == _norm(gt_prog)
            else:
                syn_ok = is_java_syntax_valid(q_code)
                lines = bug["code"].splitlines()
                gt_prog = apply_line_patch(lines, int(bug["buggy_line_num"]) - 1, bug["added_lines"])
                gt_line_norm = _norm(bug["added_lines"])
                fixed = (_norm(q_code) == _norm(gt_prog)) or (
                    bool(gt_line_norm) and gt_line_norm in _norm(q_code)
                )

            evals[bid] = {
                "top1_fix": int(fixed),
                "syntax_valid": 1.0 if syn_ok else 0.0,
                "latency_sec": dt,
            }
    finally:
        if qb_work_tmp is not None:
            qb_work_tmp.cleanup()

    return evals


def main() -> None:
    t5_tok = AutoTokenizer.from_pretrained("models/checkpoints/checkpoint-290500")
    qwen = QwenStage2Repairer()

    pareto_rows: list[dict] = []
    summary_rows: list[dict] = []

    for bname in ALL_BENCHMARKS:
        bugs = load_benchmark_bugs(bname)
        v2_d = load_ablation_v2_config_d(bname)
        bug_ids = [bid for bid in bugs if bid in v2_d]

        s1_details = load_stage1_cached_details(bname, bugs, bug_ids, t5_tok)
        qwen_raw = generate_qwen_stage2_cached(qwen, bname, bugs, bug_ids, s1_details)
        s2_evals = evaluate_qwen_outputs(bname, bugs, bug_ids, qwen_raw)

        n = len(bug_ids)
        bench_pareto: list[dict] = []
        for tau in TAUS:
            esc_count = 0
            top1_sum = 0
            syn_sum = 0.0
            lat_sum = 0.0

            for bid in bug_ids:
                s1 = s1_details[bid]
                s2 = s2_evals[bid]
                if s1["uncertainty"] >= tau:
                    esc_count += 1
                    top1_sum += s2["top1_fix"]
                    syn_sum += s2["syntax_valid"]
                    lat_sum += s1["latency_sec"] + s2["latency_sec"]
                else:
                    top1_sum += s1["top1_fix"]
                    syn_sum += s1["syntax_valid_rate"]
                    lat_sum += s1["latency_sec"]

            row = {
                "benchmark": bname,
                "tau": tau,
                "escalation_rate_pct": round((esc_count / n) * 100.0, 1),
                "top1_fixed": top1_sum,
                "syntax_valid_pct": round((syn_sum / n) * 100.0, 1),
                "avg_latency_sec": round(lat_sum / n, 2),
            }
            pareto_rows.append(row)
            bench_pareto.append(row)

        # Pick best balanced tau (0.15..0.75) maximizing top1_fixed, tie-broken by lower latency
        balanced = max(
            [r for r in bench_pareto if 0.0 < r["tau"] < 1.0],
            key=lambda r: (r["top1_fixed"], -r["avg_latency_sec"]),
        )
        base5_top1, base5_syn, base5_n = load_baseline_5ckpt_top1(bname)
        s1_only = next(r for r in bench_pareto if r["tau"] == 1.0)
        s2_only = next(r for r in bench_pareto if r["tau"] == 0.0)

        summary_rows.extend(
            [
                {"benchmark": bname, "system": "Baseline 5-Ckpt T5APR", "bugs": base5_n, "esc": "0.0%", "top1": base5_top1, "syn": f"{base5_syn:.1f}%", "lat": "-"},
                {"benchmark": bname, "system": "Stage 1 Only (1-Ckpt DPO)", "bugs": n, "esc": f"{s1_only['escalation_rate_pct']:.1f}%", "top1": s1_only["top1_fixed"], "syn": f"{s1_only['syntax_valid_pct']:.1f}%", "lat": f"{s1_only['avg_latency_sec']:.2f}s"},
                {"benchmark": bname, "system": "Standalone Qwen-1.5B", "bugs": n, "esc": f"{s2_only['escalation_rate_pct']:.1f}%", "top1": s2_only["top1_fixed"], "syn": f"{s2_only['syntax_valid_pct']:.1f}%", "lat": f"{s2_only['avg_latency_sec']:.2f}s"},
                {"benchmark": bname, "system": f"Hybrid Cascade (tau={balanced['tau']})", "bugs": n, "esc": f"{balanced['escalation_rate_pct']:.1f}%", "top1": balanced["top1_fixed"], "syn": f"{balanced['syntax_valid_pct']:.1f}%", "lat": f"{balanced['avg_latency_sec']:.2f}s"},
            ]
        )

    qwen.unload()

    out_csv = RESULTS_ROOT / "cascade_pareto.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["benchmark", "tau", "escalation_rate_pct", "top1_fixed", "syntax_valid_pct", "avg_latency_sec"],
        )
        writer.writeheader()
        writer.writerows(pareto_rows)

    print(f"\nSaved {out_csv}\n")
    print("## Hybrid APR Cascade Summary\n")
    print("| Benchmark | System | Bugs | Escalation Rate | Top-1 Fixed | Syntax Valid | Avg Latency |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        print(
            f"| {r['benchmark']} | {r['system']} | {r['bugs']} | {r['esc']} | "
            f"{r['top1']} | {r['syn']} | {r['lat']} |"
        )


if __name__ == "__main__":
    main()
