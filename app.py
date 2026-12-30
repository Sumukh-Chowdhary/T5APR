"""T5APR 100% Offline Hybrid APR Cascade & Reasoning Interface."""

from __future__ import annotations

import csv
import difflib
import gc
import json
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch

from transformers import AutoTokenizer

from pipeline.context_slicer import slice_context
from pipeline.hybrid_cascade import (
    CascadeResult,
    HybridAPRCascade,
    QwenStage2Repairer,
    compute_stage1_uncertainty,
)
from pipeline.interactive_repair import (
    LANGUAGE_CONFIGS,
    InteractiveT5APR,
    PatchCandidate,
    PipelineTrace,
    apply_line_patch,
    check_python_syntax,
    filter_valid_candidates,
    is_java_syntax_valid,
    list_available_checkpoints,
    load_benchmark_bugs,
)

TOP_K = 5
BENCHMARK_CHOICES = ["QuixBugs-Python", "QuixBugs-Java", "Bears"]
RESULTS_DIR = Path("results")
MANUAL_SUITE_PATH = Path("manual_eval/manual_test_suite.json")
MANUAL_LOG_PATH = Path("manual_eval/manual_eval_logs.csv")

PROPOSED_MODE = "Proposed: Hybrid Cascade (T5APR-DPO → Local Qwen-1.5B)"
BASELINE_MODE = "Paper Baseline (5 Ckpts × Beam 100)"
COMPARE_MODE = "Compare: Baseline vs. Proposed (Side-by-Side)"

MODE_OPTIONS = [PROPOSED_MODE, BASELINE_MODE, COMPARE_MODE]

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hero-banner {
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.10) 0%, rgba(16, 185, 129, 0.08) 100%);
    border: 1px solid #1E293B;
    border-left: 4px solid #00D4FF;
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.25rem;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 0 0 0.45rem 0;
    letter-spacing: -0.01em;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.status-pill {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: #111827;
    border: 1px solid #1E293B;
    color: #94A3B8;
}
.status-pill.accent {
    border-color: rgba(0, 212, 255, 0.4);
    color: #00D4FF;
}
.status-pill.emerald {
    border-color: rgba(16, 185, 129, 0.4);
    color: #10B981;
}
.kpi-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.75rem;
}
.kpi-label {
    font-size: 0.78rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #00D4FF;
    margin-bottom: 0.15rem;
}
.kpi-sub {
    font-size: 0.8rem;
    color: #10B981;
    font-weight: 600;
}
.route-card {
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.5rem 0 0.9rem 0;
    background: rgba(17, 24, 39, 0.75);
    font-size: 0.92rem;
}
.route-card.stage1 {
    border-left: 4px solid #10B981;
}
.route-card.stage2 {
    border-left: 4px solid #00D4FF;
}
.route-card.warn {
    border-left: 4px solid #F59E0B;
}
div[data-testid="stCodeBlock"] pre {
    border: 1px solid #1E293B;
    border-radius: 10px;
}
</style>
"""


@st.cache_resource(show_spinner="Loading CodeT5 checkpoint(s)...")
def get_engine(checkpoint_paths: tuple[str, ...]) -> InteractiveT5APR:
    return InteractiveT5APR([Path(p) for p in checkpoint_paths])


@st.cache_resource(show_spinner=False)
def get_qwen_stage2() -> QwenStage2Repairer:
    return QwenStage2Repairer()


@st.cache_data(show_spinner=False)
def get_benchmark_bugs_cached(benchmark_name: str) -> dict[str, dict[str, str]]:
    return load_benchmark_bugs(benchmark_name)


@st.cache_data(show_spinner=False)
def load_analytics_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    paper_df = pd.read_csv(RESULTS_DIR / "paper_final_table.csv")
    pareto_df = pd.read_csv(RESULTS_DIR / "cascade_pareto.csv")
    return paper_df, pareto_df


@st.cache_data(show_spinner=False)
def load_manual_test_suite() -> list[dict[str, str]]:
    if not MANUAL_SUITE_PATH.exists():
        return []
    return json.loads(MANUAL_SUITE_PATH.read_text(encoding="utf-8"))


def append_manual_eval_log(record: dict[str, str | float]) -> None:
    MANUAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "tester",
        "program_id",
        "language",
        "mode",
        "tau",
        "uncertainty",
        "routed_stage",
        "latency_sec",
        "solved",
        "reasoning_helpful",
        "notes",
        "repaired_code",
    ]
    write_header = not MANUAL_LOG_PATH.exists()
    with open(MANUAL_LOG_PATH, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: record.get(k, "") for k in fieldnames})


QUICK_LIVE_SUITE: list[dict[str, str]] = [
    {
        "name": "sum_positive (Python)",
        "language": "Python",
        "code": (
            "def sum_positive(nums):\n"
            "    total = 0\n"
            "    for n in nums:\n"
            "        if n > 0:\n"
            "            total -= n\n"
            "    return total"
        ),
    },
    {
        "name": "find_min (Python)",
        "language": "Python",
        "code": (
            "def find_min(nums):\n"
            "    m = nums[0]\n"
            "    for x in nums:\n"
            "        if x > m:\n"
            "            m = x\n"
            "    return m"
        ),
    },
    {
        "name": "sumArray (Java)",
        "language": "Java",
        "code": (
            "public static int sumArray(int[] arr) {\n"
            "    int total = 0;\n"
            "    for (int i = 0; i <= arr.length; i++) {\n"
            "        total += arr[i];\n"
            "    }\n"
            "    return total;\n"
            "}"
        ),
    },
    {
        "name": "factorial_sum (Python)",
        "language": "Python",
        "code": (
            "def factorial_sum(n):\n"
            "    total = 0\n"
            "    fact = 0\n"
            "    for i in range(1, n + 1):\n"
            "        fact *= i\n"
            "        total += fact\n"
            "    return total"
        ),
    },
]


@st.cache_data(show_spinner=False)
def _load_win_base_records() -> list[dict]:
    """Load per-bug Stage 1 U(x), baseline rank, and Stage 1/2 Top-1 win flags."""
    t5_tok = AutoTokenizer.from_pretrained("models/checkpoints/checkpoint-290500")
    records: list[dict] = []

    for b in BENCHMARK_CHOICES:
        disk_path = RESULTS_DIR / b / "outputs-multi" / "validated_reranked_candidates_100.jsonl"
        v2_path = RESULTS_DIR / f"ablation_v2_{b}.csv"
        s1_cache_path = RESULTS_DIR / "cache" / f"{b}_slice_dpo_checkpoint-290500.jsonl"
        qwen_path = RESULTS_DIR / "cache" / f"qwen15b_{b}.jsonl"
        if not (disk_path.exists() and v2_path.exists() and s1_cache_path.exists() and qwen_path.exists()):
            continue

        bugs = load_benchmark_bugs(b)
        disk_by_bug: dict[str, list[dict]] = {}
        with open(disk_path, encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    r = json.loads(raw)
                    disk_by_bug.setdefault(str(r["bugid"]), []).append(r)

        v2_df = pd.read_csv(v2_path)
        v2_d = {
            r["bug_id"]: r
            for _, r in v2_df[v2_df["config"] == "Config D (Slicing + DPO v2)"].iterrows()
        }

        s1_cache: dict[str, dict] = {}
        with open(s1_cache_path, encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    r = json.loads(raw)
                    s1_cache[r["bug_id"]] = r

        qwen_by_bug: dict[str, dict] = {}
        with open(qwen_path, encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    r = json.loads(raw)
                    qwen_by_bug[r["bug_id"]] = r

        for bid, v2_row in v2_d.items():
            if bid not in disk_by_bug or bid not in bugs or bid not in s1_cache:
                continue
            d_rows = disk_by_bug[bid]
            b_rank = next(
                (
                    i + 1
                    for i, r in enumerate(d_rows)
                    if r.get("exact_match") or (b == "QuixBugs-Python" and r.get("plausible"))
                ),
                -1,
            )
            if b_rank == 1:
                continue

            bug = bugs[bid]
            lines = bug["code"].splitlines()
            bline_num = int(bug["buggy_line_num"])
            orig_line = lines[bline_num - 1] if 1 <= bline_num <= len(lines) else ""
            orig_norm = _norm(orig_line)
            lang = bug["language"]

            entry = s1_cache[bid]
            cands: list[PatchCandidate] = []
            seen: set[str] = set()
            for rank, (seq, score) in enumerate(zip(entry["candidates"], entry["scores"])):
                patch_str = seq.strip()
                p_norm = _norm(patch_str)
                if p_norm == orig_norm or p_norm in seen:
                    continue
                seen.add(p_norm)
                patched_prog = apply_line_patch(lines, bline_num - 1, patch_str)
                if lang == "Python":
                    syn_ok, _, _ = check_python_syntax(patched_prog)
                else:
                    syn_ok = is_java_syntax_valid(patched_prog)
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

            raw_toks = len(t5_tok.encode(" ".join(bug["code"].split()), truncation=False, add_special_tokens=False))
            sliced_code = slice_context(bug["code"], bline_num, lang, max_tokens=450, tokenizer=t5_tok)
            final_toks = len(t5_tok.encode(" ".join(sliced_code.split()), truncation=False, add_special_tokens=False))
            trace = PipelineTrace(
                raw_token_count=raw_toks,
                final_token_count=final_toks,
                slicing_applied=(final_toks < raw_toks),
                total_generated=len(cands),
                surviving_count=len(cands),
            )
            surviving = filter_valid_candidates(cands, lang, trace=trace)
            u = compute_stage1_uncertainty(surviving, trace)

            s1_win = int(v2_row["top1_fix"]) == 1
            q_code = qwen_by_bug.get(bid, {}).get("repaired_code", "")
            gt_added = bug["added_lines"]
            gt_prog = apply_line_patch(lines, bline_num - 1, gt_added)
            s2_win = bool(q_code) and (
                _norm(q_code) == _norm(gt_prog)
                or (len(_norm(gt_added)) > 3 and _norm(gt_added) in _norm(q_code))
            )

            base_syn = (
                sum(1 for r in d_rows if r.get("parsable", True)) / len(d_rows) * 100.0
                if d_rows and b == "QuixBugs-Python"
                else None
            )
            prop_syn = float(v2_row["syntax_valid_rate"]) * 100.0
            syn_gain = (
                f"{prop_syn - base_syn:+.1f} pp"
                if base_syn is not None
                else f"{prop_syn:.1f}% valid"
            )

            records.append(
                {
                    "Benchmark": b,
                    "Bug ID": bid,
                    "Baseline Rank / Status": f"Rank #{b_rank}" if b_rank > 0 else "Missed (-1)",
                    "u_val": u,
                    "s1_win": s1_win,
                    "s2_win": s2_win,
                    "Syntax Gain": syn_gain,
                }
            )
    return records


def load_win_showcase_df(tau: float = 0.45) -> pd.DataFrame:
    """Filter wins at the selected tau threshold using each bug's Stage 1 U(x)."""
    rows_out: list[dict] = []
    for r in _load_win_base_records():
        u = r["u_val"]
        escalate = (tau == 0.0) or (tau < 1.0 and u > tau)
        if escalate and r["s2_win"]:
            stage_label = "🚀 Stage 2 (Escalated)"
        elif (not escalate) and r["s1_win"]:
            stage_label = "⚡ Stage 1 (Early-Exit)"
        else:
            continue

        rows_out.append(
            {
                "Benchmark": r["Benchmark"],
                "Bug ID": r["Bug ID"],
                "Baseline Rank / Status": r["Baseline Rank / Status"],
                "Stage 1 U(x)": f"{u:.2f}",
                "Proposed Stage": stage_label,
                "Proposed Status": "✅ Fixed at Top-1",
                "Syntax Gain": r["Syntax Gain"],
            }
        )
    return pd.DataFrame(rows_out)


def _norm(text: str) -> str:
    return " ".join(text.split())


def detect_pasted_language(code: str, selected: str) -> str:
    """Auto-detect Java if user pasted Java code while Language dropdown is Python."""
    if selected == "Python" and "{" in code and "def " not in code:
        if any(kw in code for kw in ("public ", "private ", "static ", "class ", "void ")):
            return "Java"
    return selected


def is_exact_match_text(repaired_code: str, gt_added: str) -> bool:
    if not gt_added:
        return False
    return _norm(gt_added) in _norm(repaired_code)


def make_unified_diff(orig_code: str, repaired_code: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            orig_code.splitlines(),
            repaired_code.splitlines(),
            fromfile="buggy",
            tofile="repaired",
            lineterm="",
        )
    )


def format_badge(candidate: PatchCandidate, ground_truth_added: str = "") -> str:
    if ground_truth_added and _norm(candidate.patched_line) == _norm(ground_truth_added):
        return "✅ Verified (Exact Match)"
    if candidate.test_passed is True:
        return "✅ Verified"
    if candidate.syntax_valid is True:
        return "✓ Syntax OK"
    if candidate.syntax_valid is False:
        return "⚠️ Syntax Error"
    return "Generated"


def render_routing_card(res: CascadeResult, tau: float) -> None:
    if res.escalated:
        st.markdown(
            f'<div class="route-card stage2">'
            f'🚀 <strong>Escalated to Stage 2 (Local Qwen2.5-Coder-1.5B)</strong> — '
            f'<code>U(x) = {res.uncertainty:.2f} &gt; τ ({tau:.2f})</code> in <code>{res.total_latency:.2f}s</code>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="route-card stage1">'
            f'⚡ <strong>Early-Exited at Stage 1 (T5APR-DPO)</strong> — '
            f'<code>U(x) = {res.uncertainty:.2f} ≤ τ ({tau:.2f})</code> in <code>{res.total_latency:.2f}s</code>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_trace_details(trace: PipelineTrace | None) -> None:
    if trace is None:
        st.caption("No trace recorded.")
        return
    st.markdown(
        f"- **Tokens Sent:** `{trace.raw_token_count}` raw → `{trace.final_token_count}` final "
        f"({'AST sliced' if trace.slicing_applied else 'full context'})\n"
        f"- **Candidate Filtering:** `{trace.total_generated}` generated → `{trace.surviving_count}` surviving "
        f"(`{trace.dropped_syntax_count}` syntax, `{trace.dropped_arity_count}` arity dropped)\n"
        f"- **Stage 1 Top-3:** " + (", ".join(f"`{x}`" for x in trace.pre_rerank_top3) or "None")
    )
    if trace.dropped_examples:
        st.markdown("**Sample Dropped Candidates:**")
        for ex in trace.dropped_examples:
            st.code(ex, language="text")


def render_compare_view(
    engine: InteractiveT5APR,
    tau: float,
    active_program: str,
    active_language: str,
    loc_mode: str,
    effective_target_line: int | None,
    error_text_input: str,
    hidden_ground_truth: str | None,
) -> None:
    """Run Baseline T5APR vs. Hybrid Cascade side-by-side."""
    with st.spinner("Running Baseline T5APR (Stage 1 base, no slicing, no DPO)..."):
        base_cands, _, base_dt = engine.repair_program(
            program=active_program,
            language=active_language,
            mode=loc_mode,
            target_line=effective_target_line,
            beam_size=25,
            num_return_per_line=25,
            error_text=error_text_input,
            max_tests=500,
            use_slicing=False,
            use_dpo_adapter=False,
        )
        base_trace = engine.last_trace

    if hidden_ground_truth is not None and base_cands:
        base_cands.sort(
            key=lambda c: (1 if _norm(c.patched_line) == _norm(hidden_ground_truth) else 0, c.score),
            reverse=True,
        )

    with st.spinner("Running Proposed Hybrid Cascade (T5APR-DPO → Local Qwen-1.5B)..."):
        cascade = HybridAPRCascade(engine, stage2_repairer=get_qwen_stage2(), tau=tau)
        prop_res = cascade.repair(
            program=active_program,
            language=active_language,
            target_line=effective_target_line,
            beam_size=25,
            error_text=error_text_input,
            include_explanation=True,
        )
        prop_trace = prop_res.trace

    base_tokens = f"{base_trace.raw_token_count} → {base_trace.final_token_count}" if base_trace else "-"
    prop_tokens = f"{prop_trace.raw_token_count} → {prop_trace.final_token_count}" if prop_trace else "-"
    base_cand_str = f"{base_trace.total_generated} → {base_trace.surviving_count} (0 dropped)" if base_trace else "-"
    prop_cand_str = (
        f"{prop_trace.total_generated} → {prop_trace.surviving_count} "
        f"({prop_trace.dropped_syntax_count} syn / {prop_trace.dropped_arity_count} arity)"
        if prop_trace
        else "-"
    )
    routing_str = (
        f"U(x)={prop_res.uncertainty:.2f} (Stage 2 Qwen)"
        if prop_res.escalated
        else f"U(x)={prop_res.uncertainty:.2f} (Stage 1 Exit)"
    )

    st.markdown("**Intermediate Stage Comparison**")
    st.markdown(
        "| Pipeline | Tokens Sent (Raw → Final) | Candidates Filtered | Uncertainty & Routing | Latency |\n"
        "|---|---|---|---|---:|\n"
        f"| **Baseline T5APR** | {base_tokens} | {base_cand_str} | N/A (Always Stage 1) | {base_dt:.2f}s |\n"
        f"| **Proposed Hybrid Cascade** | {prop_tokens} | {prop_cand_str} | {routing_str} | {prop_res.total_latency:.2f}s |"
    )

    col_base, col_prop = st.columns(2, gap="medium")

    with col_base:
        st.markdown("### Baseline T5APR")
        if not base_cands:
            st.warning("No candidates generated.")
        else:
            b_best = base_cands[0]
            st.markdown(f"**Line {b_best.line_number}** — `{format_badge(b_best, hidden_ground_truth or '')}`")
            st.code(b_best.diff_text or "(no diff)", language="diff")
            with st.expander("Intermediate Stages", expanded=False):
                render_trace_details(base_trace)
            st.markdown("**Reasoning**")
            st.caption("None (baseline is a black-box patch generator)")

    with col_prop:
        st.markdown("### Proposed Hybrid Cascade")
        render_routing_card(prop_res, tau)
        diff_txt = make_unified_diff(active_program, prop_res.repaired_code)
        st.code(diff_txt or "(no diff)", language="diff")
        st.markdown("**Repaired Code**")
        st.code(prop_res.repaired_code, language=active_language.lower())
        with st.expander("Intermediate Stages", expanded=False):
            render_trace_details(prop_trace)
        st.markdown("**Reasoning**")
        st.markdown(prop_res.explanation or "No explanation returned.")


def render_repair_output(
    engine: InteractiveT5APR,
    selected_mode: str,
    tau: float,
    active_program: str,
    active_language: str,
    effective_target_line: int | None,
    error_text_input: str,
    hidden_ground_truth: str | None,
) -> None:
    loc_mode = "Target Specific Line" if effective_target_line is not None else "Smart Auto-Scan"

    if selected_mode == COMPARE_MODE:
        render_compare_view(
            engine=engine,
            tau=tau,
            active_program=active_program,
            active_language=active_language,
            loc_mode=loc_mode,
            effective_target_line=effective_target_line,
            error_text_input=error_text_input,
            hidden_ground_truth=hidden_ground_truth,
        )
        return

    if selected_mode == BASELINE_MODE:
        with st.spinner("Running Paper Baseline (5 Ckpts × Beam 100)..."):
            candidates, _, elapsed = engine.repair_program(
                program=active_program,
                language=active_language,
                mode=loc_mode,
                target_line=effective_target_line,
                beam_size=100,
                num_return_per_line=100,
                error_text=error_text_input,
                max_tests=500,
                use_slicing=False,
                use_dpo_adapter=False,
            )
            trace = engine.last_trace

        if not candidates:
            st.warning("No repair candidates generated.")
            return

        if hidden_ground_truth is not None:
            candidates.sort(
                key=lambda c: (1 if _norm(c.patched_line) == _norm(hidden_ground_truth) else 0, c.score),
                reverse=True,
            )

        best = candidates[0]
        badge = format_badge(best, hidden_ground_truth or "")
        st.caption(f"Mode: **{selected_mode}** · Elapsed: `{elapsed:.2f}s`")
        st.markdown(f"**Top Patch (Line {best.line_number})** — `{badge}`")
        st.markdown("**Diff**")
        st.code(best.diff_text or "(no diff)", language="diff")
        st.markdown("**Repaired Code**")
        st.code(best.patched_program, language=active_language.lower())
        st.markdown("**Reasoning**")
        st.caption("None (baseline is a black-box patch generator)")

        others = candidates[1:TOP_K]
        if others:
            with st.expander("View other candidate patches", expanded=False):
                for idx, cand in enumerate(others, start=2):
                    c_badge = format_badge(cand, hidden_ground_truth or "")
                    st.markdown(
                        f"**#{idx} · Line {cand.line_number}** (`{c_badge}`, score `{cand.score:.3f}`): "
                        f"`{cand.original_line.strip()}` → `{cand.patched_line.strip() or '<delete>'}`"
                    )
                    st.code(cand.diff_text or "(no diff)", language="diff")

        with st.expander("🔍 View Intermediate Pipeline Trace", expanded=False):
            render_trace_details(trace)
        return {
            "uncertainty": "",
            "routed_stage": "Baseline 5-Ckpt",
            "latency_sec": round(elapsed, 2),
            "repaired_code": best.patched_program,
        }

    cascade = HybridAPRCascade(engine, stage2_repairer=get_qwen_stage2(), tau=tau)
    with st.spinner("Running Hybrid APR Cascade..."):
        res = cascade.repair(
            program=active_program,
            language=active_language,
            target_line=effective_target_line,
            beam_size=25,
            error_text=error_text_input,
            include_explanation=True,
        )

    st.caption(f"Mode: **{selected_mode}** · Elapsed: `{res.total_latency:.2f}s`")
    render_routing_card(res, tau)

    if hidden_ground_truth and is_exact_match_text(res.repaired_code, hidden_ground_truth):
        st.markdown("**Verification:** `✅ Verified (Exact Match)`")

    st.markdown("**Diff**")
    diff_txt = make_unified_diff(active_program, res.repaired_code)
    st.code(diff_txt or "(no diff)", language="diff")

    st.markdown("**Repaired Code**")
    st.code(res.repaired_code, language=active_language.lower())

    st.markdown("**Reasoning**")
    st.markdown(res.explanation or "No explanation returned.")

    others = res.stage1_candidates[1:TOP_K] if res.stage1_candidates else []
    if others:
        with st.expander("View Stage 1 candidate patches", expanded=False):
            for idx, cand in enumerate(others, start=2):
                c_badge = format_badge(cand, hidden_ground_truth or "")
                st.markdown(
                    f"**#{idx} · Line {cand.line_number}** (`{c_badge}`, score `{cand.score:.3f}`): "
                    f"`{cand.original_line.strip()}` → `{cand.patched_line.strip() or '<delete>'}`"
                )
                st.code(cand.diff_text or "(no diff)", language="diff")

    with st.expander("🔍 View Intermediate Pipeline Trace", expanded=False):
        render_trace_details(res.trace)

    return {
        "uncertainty": round(res.uncertainty, 3),
        "routed_stage": "Stage 2 (Qwen-1.5B)" if res.escalated else "Stage 1 (T5APR-DPO)",
        "latency_sec": round(res.total_latency, 2),
        "repaired_code": res.repaired_code,
    }


def render_analytics_tab() -> None:
    """Render KPI cards, interactive tau Pareto Frontier, and Baseline vs Proposed charts."""
    try:
        paper_df, pareto_df = load_analytics_data()
    except FileNotFoundError as exc:
        st.error(f"Missing analytics CSV: {exc}")
        return

    # Dynamic KPI computations from saved CSVs
    py_base = paper_df[(paper_df["benchmark"] == "QuixBugs-Python") & (paper_df["configuration"] == "Baseline 5-Ckpt (Exact Match)")].iloc[0]
    py_rrf = paper_df[(paper_df["benchmark"] == "QuixBugs-Python") & (paper_df["configuration"] == "Config E (RRF)")].iloc[0]
    py_casc = pareto_df[(pareto_df["benchmark"] == "QuixBugs-Python") & (pareto_df["tau"] == 0.3)].iloc[0]

    java_s2 = pareto_df[(pareto_df["benchmark"] == "QuixBugs-Java") & (pareto_df["tau"] == 0.0)].iloc[0]
    java_casc = pareto_df[(pareto_df["benchmark"] == "QuixBugs-Java") & (pareto_df["tau"] == 0.45)].iloc[0]
    java_cut = (1.0 - float(java_casc["avg_latency_sec"]) / float(java_s2["avg_latency_sec"])) * 100.0

    bears_base = paper_df[(paper_df["benchmark"] == "Bears") & (paper_df["configuration"] == "Baseline 5-Ckpt (Exact Match)")].iloc[0]
    bears_casc = pareto_df[(pareto_df["benchmark"] == "Bears") & (pareto_df["tau"] == 0.15)].iloc[0]
    bears_syn_gain = float(bears_casc["syntax_valid_pct"]) - float(bears_base["syntax_valid_pct"])

    mrr_lift = ((float(py_rrf["mrr"]) - float(py_base["mrr"])) / float(py_base["mrr"])) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Python Top-1 Gain</div>'
            f'<div class="kpi-value">{int(py_base["top1"])} → {int(py_casc["top1_fixed"])} / {int(py_base["bugs"])}</div>'
            f'<div class="kpi-sub">Hybrid Cascade vs. 5-Ckpt Baseline</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Java Latency Cut</div>'
            f'<div class="kpi-value">{float(java_s2["avg_latency_sec"]):.2f}s → {float(java_casc["avg_latency_sec"]):.2f}s</div>'
            f'<div class="kpi-sub">-{java_cut:.1f}% via Stage 1 Early-Exit</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Bears Syntax Gain</div>'
            f'<div class="kpi-value">{float(bears_base["syntax_valid_pct"]):.1f}% → {float(bears_casc["syntax_valid_pct"]):.1f}%</div>'
            f'<div class="kpi-sub">+{bears_syn_gain:.1f} pp</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Python MRR Lift (DPO+RRF)</div>'
            f'<div class="kpi-value">+{mrr_lift:.1f}%</div>'
            f'<div class="kpi-sub">{float(py_base["mrr"]):.4f} → {float(py_rrf["mrr"]):.4f}</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Interactive τ Pareto Frontier Explorer")
    c_bench, c_tau = st.columns([1, 2])
    with c_bench:
        bench_filter = st.selectbox("Benchmark", ["QuixBugs-Python", "QuixBugs-Java", "Bears", "All"], index=1)
    with c_tau:
        tau_options = sorted(pareto_df["tau"].unique().tolist())
        selected_tau = st.select_slider("Highlight Threshold (τ)", options=tau_options, value=0.45)

    plot_df = pareto_df if bench_filter == "All" else pareto_df[pareto_df["benchmark"] == bench_filter].copy()
    hi_df = plot_df[plot_df["tau"] == selected_tau].copy()
    hi_df["callout"] = hi_df.apply(
        lambda r: f"τ={r['tau']} | Top-1={int(r['top1_fixed'])} | Syn={r['syntax_valid_pct']:.1f}% | Esc={r['escalation_rate_pct']:.1f}%",
        axis=1,
    )

    color_scale = alt.Scale(
        domain=["QuixBugs-Python", "QuixBugs-Java", "Bears"],
        range=["#00D4FF", "#10B981", "#F59E0B"],
    )

    line_chart = (
        alt.Chart(plot_df)
        .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.5)
        .encode(
            x=alt.X("avg_latency_sec:Q", title="Average Latency (s)"),
            y=alt.Y("top1_fixed:Q", title="Top-1 Fixed"),
            color=alt.Color("benchmark:N", scale=color_scale, title="Benchmark"),
            tooltip=["benchmark", "tau", "top1_fixed", "syntax_valid_pct", "escalation_rate_pct", "avg_latency_sec"],
        )
    )

    glow_ring = (
        alt.Chart(hi_df)
        .mark_point(size=360, filled=False, strokeWidth=3, color="#00D4FF")
        .encode(x="avg_latency_sec:Q", y="top1_fixed:Q")
    )
    glow_dot = (
        alt.Chart(hi_df)
        .mark_point(size=140, filled=True, color="#10B981")
        .encode(x="avg_latency_sec:Q", y="top1_fixed:Q")
    )
    callout_text = (
        alt.Chart(hi_df)
        .mark_text(align="left", dx=12, dy=-10, fontSize=12, fontWeight="bold", color="#F1F5F9")
        .encode(x="avg_latency_sec:Q", y="top1_fixed:Q", text="callout:N")
    )

    pareto_layered = (
        (line_chart + glow_ring + glow_dot + callout_text)
        .properties(height=340, background="#0B1120")
        .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#F1F5F9")
        .configure_legend(labelColor="#F1F5F9", titleColor="#94A3B8")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(pareto_layered, use_container_width=True)

    # Side-by-side Grouped Bar Charts: Baseline 5-Ckpt vs Stage 1 DPO vs Hybrid Cascade
    best_taus = {"QuixBugs-Python": 0.3, "QuixBugs-Java": 0.45, "Bears": 0.15}
    bar_records: list[dict] = []
    for b in BENCHMARK_CHOICES:
        b_row = paper_df[(paper_df["benchmark"] == b) & (paper_df["configuration"] == "Baseline 5-Ckpt (Exact Match)")].iloc[0]
        s1_row = pareto_df[(pareto_df["benchmark"] == b) & (pareto_df["tau"] == 1.0)].iloc[0]
        hy_row = pareto_df[(pareto_df["benchmark"] == b) & (pareto_df["tau"] == best_taus[b])].iloc[0]

        bar_records.append({"Benchmark": b, "System": "Baseline 5-Ckpt", "Top-1 Fixed": int(b_row["top1"]), "Syntax Valid %": float(b_row["syntax_valid_pct"])})
        bar_records.append({"Benchmark": b, "System": "Stage 1 DPO", "Top-1 Fixed": int(s1_row["top1_fixed"]), "Syntax Valid %": float(s1_row["syntax_valid_pct"])})
        bar_records.append({"Benchmark": b, "System": "Hybrid Cascade", "Top-1 Fixed": int(hy_row["top1_fixed"]), "Syntax Valid %": float(hy_row["syntax_valid_pct"])})

    bar_df = pd.DataFrame(bar_records)
    sys_scale = alt.Scale(
        domain=["Baseline 5-Ckpt", "Stage 1 DPO", "Hybrid Cascade"],
        range=["#64748B", "#10B981", "#00D4FF"],
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("**Chart A: Top-1 Fixed Across Benchmarks**")
        chart_a = (
            alt.Chart(bar_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Benchmark:N", title=None),
                y=alt.Y("Top-1 Fixed:Q", title="Top-1 Fixed"),
                xOffset="System:N",
                color=alt.Color("System:N", scale=sys_scale),
                tooltip=["Benchmark", "System", "Top-1 Fixed"],
            )
            .properties(height=300, background="#0B1120")
            .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#F1F5F9")
            .configure_legend(labelColor="#F1F5F9", titleColor="#94A3B8")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_a, use_container_width=True)

    with col_b:
        st.markdown("**Chart B: Syntax Validity % Across Benchmarks**")
        chart_b = (
            alt.Chart(bar_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Benchmark:N", title=None),
                y=alt.Y("Syntax Valid %:Q", title="Syntax Valid (%)", scale=alt.Scale(domain=[0, 105])),
                xOffset="System:N",
                color=alt.Color("System:N", scale=sys_scale),
                tooltip=["Benchmark", "System", "Syntax Valid %"],
            )
            .properties(height=300, background="#0B1120")
            .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#F1F5F9")
            .configure_legend(labelColor="#F1F5F9", titleColor="#94A3B8")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_b, use_container_width=True)


def render_auto_tester_tab(selected_paths: tuple[str, ...]) -> None:
    """Tab 4: Baseline-vs-Proposed Win Showcase + Live Multi-tau Auto-Tester."""
    st.subheader("1. Where Baseline Failed & Proposed Won")
    f_col1, f_col2, f_col3 = st.columns([1, 1, 2])
    with f_col1:
        bench_sel = st.selectbox(
            "Filter Benchmark",
            ["All"] + BENCHMARK_CHOICES,
            index=0,
            key="win_bench_filter",
        )
    with f_col2:
        win_tau = st.selectbox(
            "Routing Threshold (τ)",
            [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 1.0],
            index=3,
            key="win_tau_filter",
        )

    win_df = load_win_showcase_df(tau=win_tau)
    if win_df.empty:
        with f_col3:
            st.write("")
            st.write("")
            st.caption(f"Showing **0** wins at τ = {win_tau:.2f}.")
        st.info("No win records matched at this threshold.")
    else:
        view_df = win_df if bench_sel == "All" else win_df[win_df["Benchmark"] == bench_sel]
        with f_col3:
            st.write("")
            st.write("")
            st.caption(f"Showing **{len(view_df)}** bugs where Baseline 5-Ckpt failed at Top-1 while Proposed (τ={win_tau:.2f}) fixed them.")

        st.dataframe(view_df, use_container_width=True, hide_index=True)

        if not view_df.empty:
            pick_col, btn_col = st.columns([2, 1])
            labels = [f"{r['Benchmark']} :: {r['Bug ID']}" for _, r in view_df.iterrows()]
            with pick_col:
                chosen_label = st.selectbox("Select Win Bug to Debug Live", labels, key="win_bug_pick")
            with btn_col:
                st.write("")
                st.write("")
                if st.button("🚀 Load Bug in Live Debugger", use_container_width=True):
                    b_part, id_part = chosen_label.split(" :: ", 1)
                    st.session_state["loaded_win_bench"] = b_part
                    st.session_state["loaded_win_bug"] = id_part
                    st.toast(f"Loaded {id_part} ({b_part}) — switch to 'Load Benchmark Bug' tab and click Fix!")

    st.divider()
    st.subheader("2. Live Multi-τ Automatic Tester")
    suite_mode = st.radio(
        "Test Input",
        ["Quick Live Suite (4 Programs)", "Custom Pasted Program"],
        horizontal=True,
        key="auto_suite_mode",
    )

    test_items: list[dict[str, str]] = []
    if suite_mode == "Quick Live Suite (4 Programs)":
        test_items = QUICK_LIVE_SUITE
        st.caption("Programs: `sum_positive` (Python), `find_min` (Python), `sumArray` (Java), `factorial_sum` (Python)")
    else:
        c_lang, c_code = st.columns([1, 3])
        with c_lang:
            custom_lang = st.selectbox("Language", list(LANGUAGE_CONFIGS.keys()), index=0, key="auto_custom_lang")
        with c_code:
            custom_code = st.text_area(
                "Custom Program",
                value=QUICK_LIVE_SUITE[0]["code"],
                height=140,
                key="auto_custom_code",
            )
        if custom_code.strip():
            test_items = [
                {
                    "name": "custom_program",
                    "language": detect_pasted_language(custom_code, custom_lang),
                    "code": custom_code,
                }
            ]

    tau_values = st.multiselect(
        "Select τ Thresholds to Sweep",
        [0.0, 0.15, 0.3, 0.35, 0.45, 0.6, 0.75, 1.0],
        default=[0.0, 0.35, 0.6, 1.0],
        key="auto_tau_list",
    )

    if st.button("▶ Run Auto-Sweep", type="primary"):
        if not test_items or not tau_values:
            st.warning("Provide at least one program and one τ threshold.")
            return

        sorted_taus = sorted(tau_values)
        min_tau = sorted_taus[0]
        engine = get_engine(selected_paths)
        qwen = get_qwen_stage2()

        per_prog_runs: list[dict] = []
        with st.spinner(f"Running Stage 1 (and Stage 2 where U(x) ≥ {min_tau}) across {len(test_items)} program(s)..."):
            for item in test_items:
                for mdl in engine._models.values():
                    mdl.to(engine.device)
                cands, diag, s1_dt = engine.repair_program(
                    program=item["code"],
                    language=item["language"],
                    mode="Smart Auto-Scan",
                    beam_size=25,
                    num_return_per_line=25,
                    use_slicing=True,
                    use_dpo_adapter=True,
                )
                trace = engine.last_trace
                if cands:
                    cands = filter_valid_candidates(cands, item["language"], trace=trace)
                u = compute_stage1_uncertainty(cands, trace)
                s1_syn = bool(cands and cands[0].syntax_valid is not False)

                # Run Stage 2 once only if the lowest tau can trigger escalation
                needs_s2 = (min_tau == 0.0) or (min_tau < 1.0 and u >= min_tau) or (not cands)
                s2_dt = 0.0
                s2_syn = s1_syn
                if needs_s2:
                    for mdl in engine._models.values():
                        mdl.to("cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    s1_top = cands[0].patched_line if cands else ""
                    s2_code, _, s2_dt = qwen.repair(
                        full_code=item["code"],
                        language=item["language"],
                        buggy_line_number=cands[0].line_number if cands else None,
                        stage1_top_patch=s1_top,
                        max_new_tokens=512,
                        include_explanation=False,
                    )
                    if item["language"] == "Python":
                        s2_syn, _, _ = check_python_syntax(s2_code) if s2_code else (False, None, "")
                    elif item["language"] == "Java":
                        s2_syn = is_java_syntax_valid(s2_code) if s2_code else False
                    else:
                        s2_syn = bool(s2_code)

                per_prog_runs.append(
                    {
                        "name": item["name"],
                        "u": u,
                        "s1_dt": s1_dt,
                        "s1_syn": s1_syn,
                        "s2_dt": s2_dt,
                        "s2_syn": s2_syn,
                        "has_cands": bool(cands),
                    }
                )
            qwen.unload()

        sweep_rows: list[dict] = []
        n = len(per_prog_runs)
        for t in sorted_taus:
            esc = 0
            syn_ok = 0
            lat_sum = 0.0
            for r in per_prog_runs:
                escalate = (t == 0.0) or (not r["has_cands"]) or (t < 1.0 and r["u"] >= t)
                if escalate:
                    esc += 1
                    syn_ok += int(r["s2_syn"])
                    lat_sum += r["s1_dt"] + r["s2_dt"]
                else:
                    syn_ok += int(r["s1_syn"])
                    lat_sum += r["s1_dt"]
            esc_pct = (esc / n) * 100.0
            sweep_rows.append(
                {
                    "τ": t,
                    "Early-Exit %": round(100.0 - esc_pct, 1),
                    "Escalated %": round(esc_pct, 1),
                    "Syntax Valid %": round((syn_ok / n) * 100.0, 1),
                    "Avg Latency (s)": round(lat_sum / n, 2),
                }
            )

        sweep_df = pd.DataFrame(sweep_rows)
        st.dataframe(sweep_df, use_container_width=True, hide_index=True)

        live_chart = (
            alt.Chart(sweep_df)
            .mark_line(point=alt.OverlayMarkDef(size=90, filled=True), color="#00D4FF", strokeWidth=2.5)
            .encode(
                x=alt.X("Escalated %:Q", title="Escalation Rate (%)"),
                y=alt.Y("Avg Latency (s):Q", title="Average Latency (s)"),
                tooltip=["τ", "Early-Exit %", "Escalated %", "Syntax Valid %", "Avg Latency (s)"],
            )
            .properties(height=280, background="#0B1120")
            .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#F1F5F9")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(live_chart, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="T5APR-Hybrid: Automated Program Repair",
        page_icon="🛠️",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🛠️ T5APR-Hybrid: Preference-Calibrated Automated Program Repair</div>
            <div class="pill-row">
                <span class="status-pill emerald">100% Offline</span>
                <span class="status-pill accent">{gpu_name}</span>
                <span class="status-pill">Zero API</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    checkpoints = list_available_checkpoints()
    if not checkpoints:
        st.error("No model checkpoints found in `models/checkpoints/`.")
        st.stop()

    with st.sidebar:
        st.header("Configuration")
        selected_mode = st.radio("Mode", MODE_OPTIONS, index=0)
        tau = st.slider(
            "Routing Budget (τ)",
            min_value=0.0,
            max_value=1.0,
            value=0.35,
            step=0.05,
            help="0.0 = Always Escalate (Max Depth) · 1.0 = Stage 1 Only (Max Speed)",
        )

        selected_ckpt_names = (
            [c.name for c in checkpoints]
            if selected_mode == BASELINE_MODE
            else [checkpoints[-1].name]
        )

        tester_name = st.text_input("Tester Name (for logging)", value="Tester-1", key="tester_name")

        st.divider()
        if st.button("🔄 Reset Session & Clear GPU Cache", use_container_width=True):
            st.session_state.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            st.toast("Session & GPU cache cleared — ready for fresh demo!")
            st.rerun()

    tab_paste, tab_bench, tab_analytics, tab_autotest = st.tabs(
        [
            "Paste Your Code",
            "Load Benchmark Bug",
            "📊 Benchmark Analytics & Pareto",
            "🧪 Auto-Tester & Win Showcase",
        ]
    )

    ckpt_map = {c.name: str(c) for c in checkpoints}
    selected_paths = tuple(ckpt_map[name] for name in selected_ckpt_names)

    with tab_paste:
        manual_suite = load_manual_test_suite()
        left_col, right_col = st.columns([1, 1], gap="large")
        with left_col:
            if manual_suite:
                with st.expander("📋 Quick-Load Manual Test Case (PY-01..50 / JV-01..50)", expanded=False):
                    suite_labels = [f"{it['id']} — {it['title']} ({it['language']})" for it in manual_suite]
                    picked_label = st.selectbox("Select Manual Bug", suite_labels, key="manual_pick_box")
                    if st.button("⬇️ Load Selected Program", use_container_width=True):
                        sel_idx = suite_labels.index(picked_label)
                        sel_item = manual_suite[sel_idx]
                        st.session_state["paste_code_box"] = sel_item["code"]
                        st.session_state["paste_lang_box"] = sel_item["language"]
                        st.session_state["active_manual_id"] = sel_item["id"]
                        st.rerun()

            lang_keys = list(LANGUAGE_CONFIGS.keys())
            paste_lang = st.selectbox("Language", lang_keys, index=0, key="paste_lang_box")
            paste_code = st.text_area(
                "Buggy Code",
                height=260,
                placeholder="def add(a, b): return a - b",
                key="paste_code_box",
            )
            with st.expander("Advanced Options (Target Line / Error)", expanded=False):
                paste_target_line = st.number_input("Target Line Number (0 = Auto-Scan)", min_value=0, value=0, step=1, key="paste_tl")
                paste_err = st.text_area("Error / Traceback (optional)", value="", height=80, key="paste_err")
            paste_clicked = st.button("🔧 Fix Pasted Code", type="primary", use_container_width=True)

        with right_col:
            st.subheader("Repair Output & Reasoning")
            if paste_clicked:
                if not paste_code.strip():
                    st.warning("Please enter a program first.")
                else:
                    detected_lang = detect_pasted_language(paste_code, paste_lang)
                    if detected_lang != paste_lang:
                        st.caption(f"Auto-detected language: **{detected_lang}**")
                    engine = get_engine(selected_paths)
                    meta_out = render_repair_output(
                        engine=engine,
                        selected_mode=selected_mode,
                        tau=tau,
                        active_program=paste_code,
                        active_language=detected_lang,
                        effective_target_line=int(paste_target_line) if paste_target_line > 0 else None,
                        error_text_input=paste_err,
                        hidden_ground_truth=None,
                    )
                    if meta_out is not None:
                        st.session_state["last_paste_log"] = {
                            "program_id": st.session_state.get("active_manual_id", "CUSTOM"),
                            "language": detected_lang,
                            "mode": selected_mode,
                            "tau": tau,
                            **meta_out,
                        }
            else:
                st.info("Paste buggy code (or quick-load PY-01..50 / JV-01..50) on the left and click **Fix Pasted Code**.")

            if "last_paste_log" in st.session_state:
                with st.expander("📝 Log Manual Evaluation Result", expanded=True):
                    linfo = st.session_state["last_paste_log"]
                    lc1, lc2, lc3 = st.columns([1, 1, 1])
                    with lc1:
                        log_prog_id = st.text_input("Program ID", value=str(linfo["program_id"]), key="log_prog_id")
                    with lc2:
                        log_solved = st.selectbox("Solved?", ["Yes - Correct Fix", "Partial", "No"], key="log_solved")
                    with lc3:
                        log_reason = st.selectbox("Reasoning Helpful?", ["Yes", "No", "N/A"], key="log_reason")
                    log_notes = st.text_input("Notes (optional)", value="", key="log_notes")

                    if st.button("💾 Save Log to manual_eval/manual_eval_logs.csv", use_container_width=True):
                        append_manual_eval_log(
                            {
                                "timestamp": datetime.now().isoformat(timespec="seconds"),
                                "tester": tester_name,
                                "program_id": log_prog_id.strip() or "CUSTOM",
                                "language": linfo["language"],
                                "mode": linfo["mode"],
                                "tau": linfo["tau"],
                                "uncertainty": linfo["uncertainty"],
                                "routed_stage": linfo["routed_stage"],
                                "latency_sec": linfo["latency_sec"],
                                "solved": log_solved,
                                "reasoning_helpful": log_reason,
                                "notes": log_notes.strip(),
                                "repaired_code": linfo["repaired_code"].replace("\n", "\\n"),
                            }
                        )
                        st.toast(f"Saved result for {log_prog_id}!")

                    if MANUAL_LOG_PATH.exists():
                        log_df = pd.read_csv(MANUAL_LOG_PATH)
                        solved_n = int((log_df["solved"] == "Yes - Correct Fix").sum())
                        st.caption(f"Logged so far: **{len(log_df)}** entries | Correct fixes: **{solved_n}/{len(log_df)}**")
                        st.download_button(
                            "⬇️ Download manual_eval_logs.csv",
                            data=MANUAL_LOG_PATH.read_bytes(),
                            file_name="manual_eval_logs.csv",
                            mime="text/csv",
                        )

    with tab_bench:
        left_col, right_col = st.columns([1, 1], gap="large")
        with left_col:
            saved_bench = st.session_state.get("loaded_win_bench")
            bench_idx = BENCHMARK_CHOICES.index(saved_bench) if saved_bench in BENCHMARK_CHOICES else 0
            bench_name = st.selectbox("Benchmark", BENCHMARK_CHOICES, index=bench_idx)
            bugs = get_benchmark_bugs_cached(bench_name)
            bench_clicked = False
            bench_code = ""
            bug_entry: dict[str, str] = {}
            if not bugs:
                st.warning(f"No bugs found for {bench_name}.")
            else:
                bug_keys = list(bugs.keys())
                saved_bug = st.session_state.get("loaded_win_bug")
                bug_idx = bug_keys.index(saved_bug) if saved_bug in bug_keys else 0
                bug_id = st.selectbox("Bug", bug_keys, index=bug_idx)
                bug_entry = bugs[bug_id]
                bench_code = st.text_area(
                    "Loaded Buggy Code",
                    value=bug_entry["code"],
                    height=220,
                    key=f"bench_{bench_name}_{bug_id}",
                )
                with st.expander("Advanced Options (Target Line / Error)", expanded=False):
                    bench_target_override = st.number_input("Target Line Number (0 = Auto-Target)", min_value=0, value=0, step=1, key="bench_tl")
                    bench_err = st.text_area("Error / Traceback (optional)", value="", height=80, key="bench_err")
                bench_clicked = st.button("🔧 Fix Benchmark Bug", type="primary", use_container_width=True)

        with right_col:
            st.subheader("Repair Output & Reasoning")
            if not bench_clicked:
                st.info("Select a benchmark bug on the left and click **Fix Benchmark Bug**.")
            elif not bench_code.strip():
                st.warning("Loaded code is empty.")
            else:
                engine = get_engine(selected_paths)
                eff_line = int(bench_target_override) if bench_target_override > 0 else int(bug_entry["buggy_line_num"])
                render_repair_output(
                    engine=engine,
                    selected_mode=selected_mode,
                    tau=tau,
                    active_program=bench_code,
                    active_language=bug_entry["language"],
                    effective_target_line=eff_line,
                    error_text_input=bench_err,
                    hidden_ground_truth=bug_entry["added_lines"],
                )

    with tab_analytics:
        render_analytics_tab()

    with tab_autotest:
        render_auto_tester_tab(selected_paths)


if __name__ == "__main__":
    main()
