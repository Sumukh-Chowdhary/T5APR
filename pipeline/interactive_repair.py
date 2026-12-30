"""Interactive T5APR repair, execution-guided localization, and advanced reasoning engine.

Supports:
- Fast batched GPU beam search across candidate lines
- Error/traceback parsing & automatic Python pre-execution fault localization
- AST-level semantic diffing & structured root-cause reasoning
- Optional Gemini-powered natural-language reasoning synthesis
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pygments
import torch
import tree_sitter
import tree_sitter_java
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, String
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import BENCHMARKS, CHECKPOINTS_ROOT, MAX_INPUT_LENGTH, MAX_TARGET_LENGTH
from pipeline.context_slicer import slice_context


LANGUAGE_CONFIGS: dict[str, dict[str, str]] = {
    "Python": {"prefix": "<python>", "lexer": "python"},
    "Java": {"prefix": "<java>", "lexer": "java"},
    "JavaScript": {"prefix": "<javascript>", "lexer": "javascript"},
    "C": {"prefix": "<c>", "lexer": "c"},
}


@dataclass
class PipelineTrace:
    """Telemetry capturing intermediate pipeline stages for live demo inspection."""

    raw_token_count: int = 0
    final_token_count: int = 0
    slicing_applied: bool = False
    total_generated: int = 0
    dropped_syntax_count: int = 0
    dropped_arity_count: int = 0
    dropped_examples: list[str] = field(default_factory=list)
    surviving_count: int = 0
    pre_rerank_top3: list[str] = field(default_factory=list)
    promoted_from_rank: Optional[int] = None


@dataclass
class DiagnosticInfo:
    """Captured or parsed error diagnostic used to guide localization & reasoning."""

    error_type: str = ""
    error_message: str = ""
    suspected_lines: list[int] | None = None
    raw_trace: str = ""


@dataclass
class PatchCandidate:
    """A single generated repair candidate with verification and multi-layer reasoning."""

    line_number: int
    original_line: str
    patched_line: str
    patched_program: str
    score: float
    checkpoint: str
    rank_in_line: int
    syntax_valid: Optional[bool] = None
    test_passed: Optional[bool] = None
    test_output: str = ""
    diff_text: str = ""
    change_category: str = ""
    ast_diff_summary: str = ""
    structural_reasoning: str = ""
    llm_reasoning: str = ""


def has_gemini_api_key() -> bool:
    """Return True if any GEMINI_API_KEY* environment variable is populated."""
    for idx in range(1, 6):
        if os.getenv(f"GEMINI_API_KEY_{idx}", "").strip():
            return True
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def load_benchmark_bugs(benchmark_name: str) -> dict[str, dict[str, str]]:
    """Load buggy code and hidden ground-truth patch info from generated_assets/."""
    bench = BENCHMARKS.get(benchmark_name)
    if bench is None:
        return {}
    meta_path = bench.generated_assets_root / bench.metadata_file
    if not meta_path.exists():
        return {}

    lang_map = {
        "<python>": "Python",
        "<java>": "Java",
        "<javascript>": "JavaScript",
        "<c>": "C",
    }
    language = lang_map.get(bench.prefix, "Python")
    bugs: dict[str, dict[str, str]] = {}

    with open(meta_path, encoding="utf-8") as fh:
        for raw_line in fh:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            record = json.loads(raw_line)
            for bug_id, hunks in record.items():
                if not hunks:
                    continue
                first = hunks[0]
                code = first.get("source_context", "")
                if not code:
                    continue
                removed = first.get("removed_lines", "").strip()
                buggy_line_num = 1
                if removed:
                    first_removed = removed.splitlines()[0].strip()
                    for idx, src_line in enumerate(code.splitlines(), start=1):
                        if src_line.strip() == first_removed:
                            buggy_line_num = idx
                            break
                bugs[bug_id] = {
                    "language": language,
                    "code": code,
                    "removed_lines": removed,
                    "added_lines": first.get("added_lines", "").strip(),
                    "buggy_line_num": str(buggy_line_num),
                }
    return bugs


def list_available_checkpoints(checkpoints_dir: Path = CHECKPOINTS_ROOT) -> list[Path]:
    """Return sorted checkpoint directories (newest last)."""
    if not checkpoints_dir.exists():
        return []
    dirs = [
        d
        for d in checkpoints_dir.iterdir()
        if d.is_dir() and d.name.startswith("checkpoint-") and d.name.split("-")[1].isdigit()
    ]
    return sorted(dirs, key=lambda d: int(d.name.split("-")[1]))


def remove_comments(code: str, lexer_name: str) -> str:
    """Strip comments/docstrings using Pygments, matching CoCoNuT preprocessing."""
    if not code:
        return ""
    try:
        lexer = get_lexer_by_name(lexer_name)
        tokens = pygments.lex(code, lexer)
        cleaned = [
            val
            for tok, val in tokens
            if not (tok in Comment or tok in String.Doc)
        ]
        return "".join(cleaned).strip()
    except Exception:
        return code.strip()


def format_t5apr_input(
    buggy_line: str,
    full_code: str,
    language: str,
    eos_token: str = "</s>",
    unk_token: str = "<unk>",
    buggy_line_number: Optional[int] = None,
    use_slicing: bool = False,
    max_slice_tokens: int = 450,
    tokenizer=None,
) -> str:
    """Format `<lang_prefix> <buggy_line> : <context>` for CodeT5 inference."""
    cfg = LANGUAGE_CONFIGS[language]
    prefix = cfg["prefix"]
    context_source = full_code
    if use_slicing and buggy_line_number is not None:
        context_source = slice_context(
            full_code,
            buggy_line_number=buggy_line_number,
            language=language,
            max_tokens=max_slice_tokens,
            tokenizer=tokenizer,
        )
    cleaned_context = remove_comments(context_source, cfg["lexer"])
    normalized_context = " ".join(cleaned_context.split())
    buggy_clean = buggy_line.strip()
    formatted = f"{prefix} {buggy_clean} : {normalized_context}"
    if eos_token and unk_token:
        formatted = formatted.replace(eos_token, unk_token)
    return formatted


def apply_line_patch(lines: list[str], line_idx: int, patched_line: str) -> str:
    """Replace `lines[line_idx]` while preserving its original leading indentation."""
    orig = lines[line_idx]
    indent = orig[: len(orig) - len(orig.lstrip(" \t"))]
    stripped_patch = patched_line.strip()
    new_lines = list(lines)
    if stripped_patch == "":
        del new_lines[line_idx]
    else:
        new_lines[line_idx] = f"{indent}{stripped_patch}"
    return "\n".join(new_lines)


_JAVA_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_java.language()))


def is_java_syntax_valid(code: str) -> bool:
    """Check Java syntax using tree-sitter-java (supporting bare methods or classes)."""
    raw = code.encode("utf-8", errors="replace")
    if not _JAVA_PARSER.parse(raw).root_node.has_error:
        return True
    wrapped = b"class Dummy {\n" + raw + b"\n}"
    return not _JAVA_PARSER.parse(wrapped).root_node.has_error


def has_python_arity_mismatch(code: str) -> bool:
    """Return True if a call to a locally defined Python function has wrong argument count."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    sigs: dict[str, tuple[int, Optional[int]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            pos_count = len(node.args.posonlyargs) + len(node.args.args)
            defaults_count = len(node.args.defaults)
            min_args = max(0, pos_count - defaults_count)
            max_args: Optional[int] = None if (node.args.vararg or node.args.kwarg) else pos_count + len(node.args.kwonlyargs)
            sigs[node.name] = (min_args, max_args)

    if not sigs:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in sigs:
                continue
            if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                continue
            n_passed = len(node.args) + len(node.keywords)
            min_a, max_a = sigs[fname]
            if n_passed < min_a or (max_a is not None and n_passed > max_a):
                return True
    return False


def filter_valid_candidates(
    candidates: list[PatchCandidate],
    language: str,
    trace: Optional[PipelineTrace] = None,
) -> list[PatchCandidate]:
    """Filter out syntax-invalid candidates and Python call-arity mismatches."""
    filtered: list[PatchCandidate] = []
    dropped_syn = 0
    dropped_arity = 0
    dropped_examples: list[str] = []

    for cand in candidates:
        patch_preview = cand.patched_line.strip() or "<delete>"
        if cand.syntax_valid is False:
            dropped_syn += 1
            if len(dropped_examples) < 3:
                dropped_examples.append(f"[Syntax] {patch_preview}")
            continue
        if language == "Python" and has_python_arity_mismatch(cand.patched_program):
            dropped_arity += 1
            if len(dropped_examples) < 3:
                dropped_examples.append(f"[Arity] {patch_preview}")
            continue
        filtered.append(cand)

    surviving = filtered or candidates
    if trace is not None:
        trace.dropped_syntax_count = dropped_syn
        trace.dropped_arity_count = dropped_arity
        trace.dropped_examples = dropped_examples
        trace.surviving_count = len(surviving)
        trace.pre_rerank_top3 = [
            f"L{c.line_number}: {c.patched_line.strip() or '<delete>'} ({c.score:.3f})"
            for c in surviving[:3]
        ]
    return surviving


def check_python_syntax(code: str) -> tuple[bool, Optional[int], str]:
    """Return `(is_valid, error_line, error_msg)` for Python code."""
    try:
        ast.parse(code)
        return True, None, ""
    except SyntaxError as exc:
        return False, exc.lineno, f"SyntaxError: {exc.msg}"


def parse_error_diagnostic(error_text: str, total_lines: int) -> DiagnosticInfo:
    """Extract error type, message, and line numbers from a user-pasted traceback/error."""
    if not error_text.strip():
        return DiagnosticInfo()

    lines_found: list[int] = []
    # Match Python (`line 12`), Java/JS (`:12:`), C (`error: ... :12`), or generic `line 12`
    for match in re.finditer(r"(?:\bline\s+|:)(\d+)(?::|\b)", error_text, re.IGNORECASE):
        ln = int(match.group(1))
        if 1 <= ln <= total_lines and ln not in lines_found:
            lines_found.append(ln)

    non_empty = [ln.strip() for ln in error_text.strip().splitlines() if ln.strip()]
    last_line = non_empty[-1] if non_empty else ""
    err_type = ""
    err_msg = last_line
    if ":" in last_line:
        parts = last_line.split(":", 1)
        if len(parts[0].split()) <= 3:
            err_type = parts[0].strip()
            err_msg = parts[1].strip()

    return DiagnosticInfo(
        error_type=err_type,
        error_message=err_msg,
        suspected_lines=lines_found or None,
        raw_trace=error_text.strip(),
    )


def run_python_test(program_code: str, test_code: str = "", timeout: int = 3) -> tuple[bool, str]:
    """Execute `program_code` (+ optional `test_code`) in an isolated subprocess."""
    combined = program_code.rstrip()
    if test_code.strip():
        combined = f"{combined}\n\n{test_code.strip()}\n"
    else:
        combined = f"{combined}\n"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(combined)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip() or "Execution succeeded (all assertions passed)."
        err = (proc.stderr or proc.stdout or "").strip()
        return False, err
    except subprocess.TimeoutExpired:
        return False, f"TimeoutError: Execution timed out after {timeout}s (possible infinite loop)."
    except Exception as exc:
        return False, str(exc)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def diagnose_python_program(program_code: str, test_code: str = "", error_text: str = "") -> DiagnosticInfo:
    """Combine user-pasted error text with automatic Python syntax & execution diagnostics."""
    total_lines = len(program_code.splitlines())
    if error_text.strip():
        return parse_error_diagnostic(error_text, total_lines)

    syntax_ok, syn_line, syn_msg = check_python_syntax(program_code)
    if not syntax_ok:
        return DiagnosticInfo(
            error_type="SyntaxError",
            error_message=syn_msg,
            suspected_lines=[syn_line] if syn_line else None,
            raw_trace=syn_msg,
        )

    if test_code.strip():
        passed, output = run_python_test(program_code, test_code)
        if not passed:
            diag = parse_error_diagnostic(output, total_lines)
            if not diag.raw_trace:
                diag.raw_trace = output
            return diag

    return DiagnosticInfo()


def describe_python_ast_diff(original_line: str, patched_line: str) -> str:
    """Compare single-line Python ASTs to explain structural/operator/symbol changes."""
    try:
        orig_tree = ast.parse(original_line.strip())
        patch_tree = ast.parse(patched_line.strip())
    except SyntaxError:
        return "Token-level replacement (partial statement or non-standalone syntax)."

    orig_nodes = [type(n).__name__ for n in ast.walk(orig_tree)]
    patch_nodes = [type(n).__name__ for n in ast.walk(patch_tree)]

    added = [n for n in patch_nodes if patch_nodes.count(n) > orig_nodes.count(n)]
    removed = [n for n in orig_nodes if orig_nodes.count(n) > patch_nodes.count(n)]

    orig_names = [n.id for n in ast.walk(orig_tree) if isinstance(n, ast.Name)]
    patch_names = [n.id for n in ast.walk(patch_tree) if isinstance(n, ast.Name)]

    details: list[str] = []
    if removed or added:
        details.append(f"AST nodes changed (`{', '.join(dict.fromkeys(removed)) or 'none'}` → `{', '.join(dict.fromkeys(added)) or 'none'}`)")
    if orig_names != patch_names:
        details.append(f"Identifiers (`{' '.join(orig_names)}` → `{' '.join(patch_names)}`)")
    if not details:
        details.append("Constant/literal or expression structure refined")
    return "; ".join(details) + "."


def classify_change(original_line: str, patched_line: str) -> str:
    """Heuristically classify the repair pattern for structural reasoning."""
    orig = original_line.strip()
    patch = patched_line.strip()
    if not patch:
        return "Statement Deletion"
    if not orig:
        return "Statement Insertion"

    op_tokens = ("==", "!=", "<=", ">=", "<", ">", "+=", "-=", "&=", "|=", "^=", "+", "-", "*", "//", "/", "%", "&", "|", "^", "and", "or", "not")
    orig_ops = [t for t in op_tokens if t in orig]
    patch_ops = [t for t in op_tokens if t in patch]
    if orig_ops != patch_ops:
        return "Operator / Condition Fix"

    if any(k in orig or k in patch for k in ("range(", "len(", "- 1", "+ 1", "0", "1")):
        if orig.replace(" ", "") != patch.replace(" ", ""):
            return "Boundary / Off-by-One Adjustment"

    if orig.startswith("return ") and patch.startswith("return "):
        return "Return Expression Fix"

    if orig.startswith(("if ", "elif ", "while ")) or patch.startswith(("if ", "elif ", "while ")):
        return "Control-Flow Condition Fix"

    return "Expression / Identifier Repair"


def build_structural_reasoning(
    candidate: PatchCandidate,
    diagnostic: Optional[DiagnosticInfo] = None,
    score_margin: Optional[float] = None,
    language: str = "Python",
) -> str:
    """Build deterministic, multi-part reasoning from diagnostics, AST diff, and verification."""
    parts = [
        f"**1. Root-Cause Signal:** "
        + (
            f"`{diagnostic.error_type or 'Runtime/Syntax Error'}` — {diagnostic.error_message}"
            if diagnostic and diagnostic.error_message
            else f"Localized via T5APR likelihood ranking on line {candidate.line_number}."
        ),
        f"**2. Repair Pattern:** {candidate.change_category} on line {candidate.line_number}: "
        f"`{candidate.original_line.strip() or '<empty>'}` → `{candidate.patched_line.strip() or '<deleted>'}`",
    ]
    if candidate.ast_diff_summary:
        parts.append(f"**3. Semantic / AST Analysis:** {candidate.ast_diff_summary}")

    conf_str = f"log-score `{candidate.score:.4f}` (checkpoint `{candidate.checkpoint}`, beam #{candidate.rank_in_line + 1}"
    if score_margin is not None:
        conf_str += f", margin over next candidate: `+{score_margin:.4f}`"
    conf_str += ")"
    parts.append(f"**4. Model Confidence:** {conf_str}")

    if candidate.test_passed is True:
        parts.append(f"**5. Execution Verification:** Passed ({candidate.test_output.splitlines()[-1]}).")
    elif candidate.test_passed is False:
        last_err = candidate.test_output.splitlines()[-1] if candidate.test_output else "Failed"
        parts.append(f"**5. Execution Verification:** Failed ({last_err}).")
    elif candidate.syntax_valid is True:
        label = "Valid Python AST." if language == "Python" else (
            "Valid Java (tree-sitter)." if language == "Java" else "Valid syntax."
        )
        parts.append(f"**5. Syntax Check:** {label}")
    elif candidate.syntax_valid is False:
        label = "Invalid Python syntax." if language == "Python" else (
            "Invalid Java syntax." if language == "Java" else "Invalid syntax."
        )
        parts.append(f"**5. Syntax Check:** {label}")

    return "\n\n".join(parts)


def generate_llm_reasoning(
    buggy_program: str,
    candidate: PatchCandidate,
    language: str,
    diagnostic: Optional[DiagnosticInfo] = None,
) -> str:
    """Generate structured natural-language reasoning via Gemini API."""
    api_key = None
    for idx in range(1, 6):
        val = os.getenv(f"GEMINI_API_KEY_{idx}", "").strip()
        if val:
            api_key = val
            break
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "LLM reasoning unavailable (no GEMINI_API_KEY configured in .env)."

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    err_ctx = f"\nObserved error/traceback:\n```\n{diagnostic.raw_trace}\n```\n" if diagnostic and diagnostic.raw_trace else ""

    prompt = (
        f"You are an Automated Program Repair (APR) reasoning assistant analyzing a T5APR patch for {language}.\n"
        f"Original buggy program:\n```{language.lower()}\n{buggy_program}\n```\n"
        f"{err_ctx}"
        f"T5APR modified line {candidate.line_number}:\n"
        f"  Before: {candidate.original_line.strip()}\n"
        f"  After:  {candidate.patched_line.strip()}\n"
        f"AST/Pattern signal: {candidate.change_category}. {candidate.ast_diff_summary}\n\n"
        "Provide concise, structured reasoning with three short bullet points:\n"
        "- **Root Cause:** Why the original code fails.\n"
        "- **Fix Mechanism:** How the patch changes program behavior.\n"
        "- **Verification / Edge Cases:** Whether it fully resolves the issue or has any edge-case caveats.\n"
    )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model_name, contents=prompt)
        return (response.text or "").strip() or "No explanation returned."
    except Exception as exc:
        return f"LLM reasoning error: {exc}"


def rerank_and_explain_with_gemini(
    buggy_program: str,
    candidates: list[PatchCandidate],
    language: str,
    diagnostic: Optional[DiagnosticInfo] = None,
    trace: Optional[PipelineTrace] = None,
) -> tuple[int, str]:
    """In one Gemini call, select the best T5APR candidate (1..N) and output 3-bullet reasoning."""
    if not candidates:
        return 0, ""

    top_cands = candidates[:8]
    api_key = None
    for idx in range(1, 6):
        val = os.getenv(f"GEMINI_API_KEY_{idx}", "").strip()
        if val:
            api_key = val
            break
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return 0, "LLM reasoning unavailable (no GEMINI_API_KEY configured in .env)."

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    err_ctx = f"\nObserved error/traceback:\n```\n{diagnostic.raw_trace}\n```\n" if diagnostic and diagnostic.raw_trace else ""

    cand_lines = []
    for i, c in enumerate(top_cands, start=1):
        cand_lines.append(
            f"{i}. Line {c.line_number}: `{c.original_line.strip()}` -> `{c.patched_line.strip() or '<delete>'}` (score {c.score:.3f})"
        )
    cand_block = "\n".join(cand_lines)

    prompt = (
        f"You are evaluating Automated Program Repair (T5APR) patch candidates for a {language} program.\n"
        f"Original buggy program:\n```{language.lower()}\n{buggy_program}\n```\n"
        f"{err_ctx}\n"
        f"T5APR Candidate Patches:\n{cand_block}\n\n"
        "Instructions:\n"
        "1. Select the index (1 to " + str(len(top_cands)) + ") of the logically correct T5APR patch. "
        "Do NOT invent a new patch; you MUST choose from the numbered candidates above.\n"
        "2. Provide a crisp 3-bullet explanation for the selected patch using these exact bold labels:\n"
        "- **Root Cause:** ...\n"
        "- **Fix Mechanism:** ...\n"
        "- **Edge Cases:** ...\n\n"
        'Respond strictly as JSON: {"selected_index": <int>, "reasoning": "<3-bullet markdown string>"}'
    )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model_name, contents=prompt)
        raw = (response.text or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        data = json.loads(raw)
        sel = int(data.get("selected_index", 1)) - 1
        if not (0 <= sel < len(top_cands)):
            sel = 0
        if trace is not None:
            trace.promoted_from_rank = sel + 1
        reasoning = str(data.get("reasoning", "")).strip()
        return sel, reasoning or "No explanation returned."
    except Exception as exc:
        return 0, f"LLM reranking/reasoning fallback (error: {exc})."


DEFAULT_ADAPTER_PATH = CHECKPOINTS_ROOT.parent / "lora_dpo_adapters" / "checkpoint-290500"


class InteractiveT5APR:
    """Loads CodeT5 checkpoints (and optional LoRA-DPO adapters) for fast batched repair."""

    def __init__(
        self,
        checkpoint_paths: list[Path],
        adapter_path: Optional[Path] = DEFAULT_ADAPTER_PATH,
    ) -> None:
        if not checkpoint_paths:
            raise ValueError("At least one checkpoint path is required.")
        self.checkpoint_paths = [Path(p) for p in checkpoint_paths]
        self.adapter_path = (
            Path(adapter_path)
            if (adapter_path is not None and Path(adapter_path).exists())
            else None
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_paths[0])
        self._models: dict[tuple[str, bool], object] = {}
        self.last_trace: Optional[PipelineTrace] = None

    def _resolve_adapter_for_ckpt(self, checkpoint_path: Path) -> Optional[Path]:
        multi_dir = CHECKPOINTS_ROOT.parent / "lora_dpo_adapters" / checkpoint_path.name
        if multi_dir.exists():
            return multi_dir
        if checkpoint_path.name == "checkpoint-290500" and self.adapter_path is not None:
            return self.adapter_path
        return None

    def _get_model(self, checkpoint_path: Path, use_dpo_adapter: bool = True):
        resolved_adapter = self._resolve_adapter_for_ckpt(checkpoint_path) if use_dpo_adapter else None
        apply_adapter = resolved_adapter is not None
        key = (str(checkpoint_path), apply_adapter)
        if key not in self._models:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                checkpoint_path, torch_dtype=self.dtype
            ).to(self.device)
            if apply_adapter and resolved_adapter is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(resolved_adapter))
                print(f"[T5APR] Loaded LoRA-DPO adapter from {resolved_adapter} onto {checkpoint_path.name}")
            model.eval()
            self._models[key] = model
        return self._models[key]

    def generate_for_lines_batch(
        self,
        program: str,
        line_numbers: list[int],
        language: str,
        beam_size: int = 10,
        num_return_sequences: int = 5,
        test_code: str = "",
        diagnostic: Optional[DiagnosticInfo] = None,
        batch_size: int = 8,
        max_tests: int = 500,
        use_slicing: bool = True,
        use_dpo_adapter: bool = True,
    ) -> tuple[list[PatchCandidate], float]:
        """Generate and rank patches for multiple lines in GPU batches. Returns `(candidates, elapsed_sec)`."""
        t0 = time.perf_counter()
        lines = program.splitlines()
        valid_lines = [ln for ln in line_numbers if 1 <= ln <= len(lines)]
        if not valid_lines:
            return [], 0.0

        eos_tok = self.tokenizer.eos_token or "</s>"
        unk_tok = self.tokenizer.unk_token or "<unk>"
        raw_prompt_sample = format_t5apr_input(
            lines[valid_lines[0] - 1],
            program,
            language,
            eos_tok,
            unk_tok,
            buggy_line_number=valid_lines[0],
            use_slicing=False,
            tokenizer=self.tokenizer,
        )
        raw_tok_count = len(self.tokenizer.encode(raw_prompt_sample, truncation=False, add_special_tokens=False))

        prompts = [
            format_t5apr_input(
                lines[ln - 1],
                program,
                language,
                eos_tok,
                unk_tok,
                buggy_line_number=ln,
                use_slicing=use_slicing,
                tokenizer=self.tokenizer,
            )
            for ln in valid_lines
        ]
        final_tok_count = max(
            len(self.tokenizer.encode(p, truncation=False, add_special_tokens=False))
            for p in prompts
        )
        for ln, prompt in zip(valid_lines, prompts):
            print(f"[T5APR DEBUG] Input prompt (L{ln}): {prompt}")

        num_ret = min(num_return_sequences, beam_size)
        seen_patches: dict[tuple[int, str], PatchCandidate] = {}

        for ckpt_path in self.checkpoint_paths:
            model = self._get_model(ckpt_path, use_dpo_adapter=use_dpo_adapter)
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                batch_line_nums = valid_lines[start : start + batch_size]

                encoded = self.tokenizer(
                    batch_prompts,
                    padding="longest",
                    truncation=True,
                    max_length=MAX_INPUT_LENGTH,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)

                with torch.inference_mode():
                    outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        num_beams=beam_size,
                        early_stopping=True,
                        max_length=MAX_TARGET_LENGTH,
                        num_return_sequences=num_ret,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )

                decoded = self.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
                scores = outputs.sequences_scores.cpu().tolist()

                for i, line_num in enumerate(batch_line_nums):
                    line_idx = line_num - 1
                    orig_line = lines[line_idx]
                    chunk_seqs = decoded[i * num_ret : (i + 1) * num_ret]
                    chunk_scores = scores[i * num_ret : (i + 1) * num_ret]

                    for rank, (seq, score) in enumerate(zip(chunk_seqs, chunk_scores)):
                        patched_line = seq.strip()
                        if " ".join(patched_line.split()) == " ".join(orig_line.split()):
                            continue

                        key = (line_num, " ".join(patched_line.split()))
                        if key in seen_patches and seen_patches[key].score >= score:
                            continue

                        patched_program = apply_line_patch(lines, line_idx, patched_line)
                        syntax_valid: Optional[bool] = None
                        test_passed: Optional[bool] = None
                        test_output = ""
                        ast_summary = ""

                        if language == "Python":
                            syntax_valid, _, _ = check_python_syntax(patched_program)
                            if syntax_valid:
                                ast_summary = describe_python_ast_diff(orig_line, patched_line)
                        elif language == "Java":
                            syntax_valid = is_java_syntax_valid(patched_program)

                        diff_text = "\n".join(
                            difflib.unified_diff(
                                lines,
                                patched_program.splitlines(),
                                fromfile="buggy",
                                tofile="patched",
                                lineterm="",
                            )
                        )

                        cand = PatchCandidate(
                            line_number=line_num,
                            original_line=orig_line,
                            patched_line=patched_line,
                            patched_program=patched_program,
                            score=float(score),
                            checkpoint=ckpt_path.name,
                            rank_in_line=rank,
                            syntax_valid=syntax_valid,
                            test_passed=test_passed,
                            test_output=test_output,
                            diff_text=diff_text,
                            change_category=classify_change(orig_line, patched_line),
                            ast_diff_summary=ast_summary,
                        )
                        seen_patches[key] = cand

        candidates = list(seen_patches.values())
        # Pre-sort by suspected line, syntax validity, and score before running tests
        candidates.sort(
            key=lambda c: (
                1 if (diagnostic and diagnostic.suspected_lines and c.line_number in diagnostic.suspected_lines) else 0,
                1 if c.syntax_valid is not False else 0,
                c.score,
            ),
            reverse=True,
        )

        if language == "Python" and test_code.strip():
            tested_count = 0
            for cand in candidates:
                if cand.syntax_valid is False:
                    continue
                if tested_count >= max_tests:
                    break
                cand.test_passed, cand.test_output = run_python_test(
                    cand.patched_program, test_code, timeout=3
                )
                tested_count += 1
                if cand.test_passed is True:
                    break

        candidates.sort(
            key=lambda c: (
                1 if c.test_passed is True else 0,
                1 if (diagnostic and diagnostic.suspected_lines and c.line_number in diagnostic.suspected_lines) else 0,
                1 if c.syntax_valid is not False else 0,
                c.score,
            ),
            reverse=True,
        )

        for idx, cand in enumerate(candidates):
            margin = (cand.score - candidates[idx + 1].score) if idx + 1 < len(candidates) else None
            cand.structural_reasoning = build_structural_reasoning(cand, diagnostic, margin, language=language)

        self.last_trace = PipelineTrace(
            raw_token_count=raw_tok_count,
            final_token_count=final_tok_count,
            slicing_applied=bool(use_slicing and final_tok_count < raw_tok_count),
            total_generated=len(candidates),
            surviving_count=len(candidates),
            pre_rerank_top3=[
                f"L{c.line_number}: {c.patched_line.strip() or '<delete>'} ({c.score:.3f})"
                for c in candidates[:3]
            ],
        )

        elapsed = time.perf_counter() - t0
        return candidates, elapsed

    def repair_program(
        self,
        program: str,
        language: str,
        mode: str = "Smart Auto-Scan",
        target_line: Optional[int] = None,
        beam_size: int = 10,
        num_return_per_line: int = 5,
        test_code: str = "",
        error_text: str = "",
        max_tests: int = 500,
        use_slicing: bool = True,
        use_dpo_adapter: bool = True,
    ) -> tuple[list[PatchCandidate], DiagnosticInfo, float]:
        """Unified entry point supporting targeted, error-guided, and batched full-program repair."""
        lines = program.splitlines()
        diagnostic = (
            diagnose_python_program(program, test_code, error_text)
            if language == "Python"
            else parse_error_diagnostic(error_text, len(lines))
        )

        if mode == "Target Specific Line" and target_line is not None:
            candidate_lines = [target_line]
        elif diagnostic.suspected_lines and mode == "Error-Guided (Fastest)":
            candidate_lines = diagnostic.suspected_lines
        else:
            skip_prefixes = ("#", "//", "/*", "*", "import ", "from ", "{", "}")
            candidate_lines = []
            for idx, raw_line in enumerate(lines, start=1):
                stripped = raw_line.strip()
                if not stripped or stripped.startswith(skip_prefixes):
                    continue
                if language == "Python" and stripped.startswith(("def ", "class ")) and stripped.endswith(":"):
                    continue
                candidate_lines.append(idx)
            # Prioritize suspected lines first if available
            if diagnostic.suspected_lines:
                sus = [ln for ln in diagnostic.suspected_lines if ln in candidate_lines]
                rest = [ln for ln in candidate_lines if ln not in sus]
                candidate_lines = sus + rest

        candidates, elapsed = self.generate_for_lines_batch(
            program=program,
            line_numbers=candidate_lines,
            language=language,
            beam_size=beam_size,
            num_return_sequences=num_return_per_line,
            test_code=test_code,
            diagnostic=diagnostic,
            max_tests=max_tests,
            use_slicing=use_slicing,
            use_dpo_adapter=use_dpo_adapter,
        )
        return candidates, diagnostic, elapsed
