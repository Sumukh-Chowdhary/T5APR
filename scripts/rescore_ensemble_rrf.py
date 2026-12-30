"""CPU-only RRF rescoring & apples-to-apples Exact-Match comparison table.

Re-scores:
1. Baseline 5-Ckpt (Disk) on exact-match + tree-sitter-java syntax validity
2. Config E (max-score) across all 5 cached DPO checkpoints (up to 500)
3. Config E (RRF) with Reciprocal Rank Fusion + syntax-first sorting (up to 500)
"""

from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import tree_sitter
import tree_sitter_java

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.interactive_repair import (
    apply_line_patch,
    list_available_checkpoints,
    load_benchmark_bugs,
)

RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = RESULTS_ROOT / "cache"
BENCHMARKS = ["QuixBugs-Python", "QuixBugs-Java", "Bears"]

_JAVA_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_java.language()))


def _norm(text: str) -> str:
    return " ".join(text.split())


def is_python_syntax_valid(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def is_java_syntax_valid(code: str) -> bool:
    raw = code.encode("utf-8", errors="replace")
    if not _JAVA_PARSER.parse(raw).root_node.has_error:
        return True
    wrapped = b"class Dummy {\n" + raw + b"\n}"
    return not _JAVA_PARSER.parse(wrapped).root_node.has_error


def check_syntax(lines: list[str], bline_num: int, patch_str: str, lang: str) -> bool:
    patched = apply_line_patch(lines, bline_num - 1, patch_str)
    if lang == "Python":
        return is_python_syntax_valid(patched)
    return is_java_syntax_valid(patched)


def score_ranked_list(ranks: list[int], syntax_rates: list[float], total: int) -> dict[str, float | int]:
    top1 = sum(1 for r in ranks if 1 <= r <= 1)
    top5 = sum(1 for r in ranks if 1 <= r <= 5)
    top10 = sum(1 for r in ranks if 1 <= r <= 10)
    top100 = sum(1 for r in ranks if 1 <= r <= 100)
    top500 = sum(1 for r in ranks if 1 <= r <= 500)
    mrr = sum((1.0 / r) for r in ranks if r > 0) / total if total else 0.0
    syn = (sum(syntax_rates) / len(syntax_rates)) if syntax_rates else 0.0
    return {
        "bugs": total,
        "top1": top1,
        "top5": top5,
        "top10": top10,
        "top100": top100,
        "top500": top500,
        "mrr": round(mrr, 4),
        "syntax_valid_pct": round(syn * 100.0, 1),
    }


def evaluate_baseline_disk(
    benchmark: str,
    bug_items: list[tuple[str, dict[str, str]]],
) -> dict[str, float | int]:
    path = RESULTS_ROOT / benchmark / "outputs-multi" / "validated_reranked_candidates_100.jsonl"
    by_bug: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            by_bug.setdefault(str(row["bugid"]), []).append(row)

    ranks: list[int] = []
    syntax_rates: list[float] = []

    for bug_id, bug in bug_items:
        rows = by_bug[bug_id]
        lines = bug["code"].splitlines()
        bline_num = int(bug["buggy_line_num"])
        gt_norm = _norm(bug["added_lines"])
        lang = bug["language"]

        em_rank = -1
        syn_ok_count = 0
        for r_idx, row in enumerate(rows, start=1):
            patch_str = str(row.get("decoded_sequences", "")).strip()
            norm_patch = _norm(str(row.get("normalized_patch", patch_str)))
            if em_rank == -1 and (bool(row.get("exact_match")) or norm_patch == gt_norm):
                em_rank = r_idx

            if lang == "Python":
                syn_ok = bool(row.get("parsable", True))
            else:
                syn_ok = is_java_syntax_valid(apply_line_patch(lines, bline_num - 1, patch_str))
            if syn_ok:
                syn_ok_count += 1

        ranks.append(em_rank)
        syntax_rates.append(syn_ok_count / len(rows) if rows else 0.0)

    return score_ranked_list(ranks, syntax_rates, len(bug_items))


def load_cached_checkpoints(
    benchmark: str,
    ckpts: list[Path],
) -> list[dict[str, dict]]:
    per_ckpt: list[dict[str, dict]] = []
    for ckpt in ckpts:
        cfile = CACHE_ROOT / f"{benchmark}_slice_dpo_{ckpt.name}.jsonl"
        if not cfile.exists():
            raise FileNotFoundError(f"Missing cache file: {cfile}")
        by_bug: dict[str, dict] = {}
        with open(cfile, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                by_bug[row["bug_id"]] = row
        per_ckpt.append(by_bug)
    return per_ckpt


def evaluate_config_e(
    bug_items: list[tuple[str, dict[str, str]]],
    per_ckpt_maps: list[dict[str, dict]],
    use_rrf: bool,
) -> dict[str, float | int]:
    ranks: list[int] = []
    syntax_rates: list[float] = []

    for bug_id, bug in bug_items:
        lines = bug["code"].splitlines()
        bline_num = int(bug["buggy_line_num"])
        orig_line = lines[bline_num - 1] if 1 <= bline_num <= len(lines) else ""
        orig_norm = _norm(orig_line)
        gt_norm = _norm(bug["added_lines"])
        lang = bug["language"]

        if not use_rrf:
            best_by_norm: dict[str, tuple[str, float]] = {}
            for cmap in per_ckpt_maps:
                entry = cmap[bug_id]
                for seq, score in zip(entry["candidates"], entry["scores"]):
                    seq_clean = seq.strip()
                    norm_seq = _norm(seq_clean)
                    if norm_seq == orig_norm:
                        continue
                    if norm_seq not in best_by_norm or score > best_by_norm[norm_seq][1]:
                        best_by_norm[norm_seq] = (seq_clean, float(score))
            ordered = [p for p, _ in sorted(best_by_norm.values(), key=lambda x: x[1], reverse=True)]
            syn_flags = [check_syntax(lines, bline_num, p, lang) for p in ordered]
        else:
            rrf_scores: dict[str, float] = {}
            raw_rep: dict[str, str] = {}
            best_seq_score: dict[str, float] = {}
            for cmap in per_ckpt_maps:
                entry = cmap[bug_id]
                seen_in_ckpt: set[str] = set()
                rank_counter = 0
                for seq, score in zip(entry["candidates"], entry["scores"]):
                    seq_clean = seq.strip()
                    norm_seq = _norm(seq_clean)
                    if norm_seq == orig_norm or norm_seq in seen_in_ckpt:
                        continue
                    seen_in_ckpt.add(norm_seq)
                    rank_counter += 1
                    rrf_scores[norm_seq] = rrf_scores.get(norm_seq, 0.0) + (1.0 / (60.0 + rank_counter))
                    if norm_seq not in best_seq_score or score > best_seq_score[norm_seq]:
                        best_seq_score[norm_seq] = float(score)
                        raw_rep[norm_seq] = seq_clean

            enriched = []
            for norm_seq, r_score in rrf_scores.items():
                p_str = raw_rep[norm_seq]
                syn_ok = check_syntax(lines, bline_num, p_str, lang)
                enriched.append((syn_ok, r_score, best_seq_score[norm_seq], p_str))

            enriched.sort(key=lambda x: (1 if x[0] else 0, x[1], x[2]), reverse=True)
            ordered = [x[3] for x in enriched]
            syn_flags = [x[0] for x in enriched]

        em_rank = next((i + 1 for i, p in enumerate(ordered) if _norm(p) == gt_norm), -1)
        ranks.append(em_rank)
        syntax_rates.append((sum(1 for ok in syn_flags if ok) / len(syn_flags)) if syn_flags else 0.0)

    return score_ranked_list(ranks, syntax_rates, len(bug_items))


def main() -> None:
    ckpts = list_available_checkpoints()
    table_rows: list[dict[str, str | int | float]] = []

    for bname in BENCHMARKS:
        bugs = load_benchmark_bugs(bname)
        disk_path = RESULTS_ROOT / bname / "outputs-multi" / "validated_reranked_candidates_100.jsonl"
        disk_ids: set[str] = set()
        with open(disk_path, encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    disk_ids.add(str(json.loads(raw)["bugid"]))

        bug_items = [(bid, b) for bid, b in bugs.items() if bid in disk_ids]
        per_ckpt_maps = load_cached_checkpoints(bname, ckpts)

        base_metrics = evaluate_baseline_disk(bname, bug_items)
        max_metrics = evaluate_config_e(bug_items, per_ckpt_maps, use_rrf=False)
        rrf_metrics = evaluate_config_e(bug_items, per_ckpt_maps, use_rrf=True)

        for label, m in [
            ("Baseline 5-Ckpt (Exact Match)", base_metrics),
            ("Config E (max-score)", max_metrics),
            ("Config E (RRF)", rrf_metrics),
        ]:
            table_rows.append({"benchmark": bname, "configuration": label, **m})

    out_csv = RESULTS_ROOT / "paper_final_table.csv"
    fieldnames = [
        "benchmark",
        "configuration",
        "bugs",
        "top1",
        "top5",
        "top10",
        "top100",
        "top500",
        "mrr",
        "syntax_valid_pct",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    print(f"Saved {out_csv}\n")
    print("| Benchmark | Configuration | Bugs | Top-1 | Top-5 | Top-10 | Top-100 | Top-500 | MRR | Syntax Valid |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in table_rows:
        print(
            f"| {r['benchmark']} | {r['configuration']} | {r['bugs']} | "
            f"{r['top1']} | {r['top5']} | {r['top10']} | {r['top100']} | {r['top500']} | "
            f"{r['mrr']:.4f} | {r['syntax_valid_pct']:.1f}% |"
        )


if __name__ == "__main__":
    main()
