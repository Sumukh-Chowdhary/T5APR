"""Fast outer-loop ablation evaluation for T5APR (Slicing + LoRA-DPO v2).

Evaluates Configs A-E on exact intersecting bug IDs with the saved 5-ckpt baseline:
- Outer-loop checkpoint generation (no VRAM thrashing) + JSONL disk cache
- Real Python execution validation via QuixBugs pytest (timeout=1.5s, cached)
- Real Java syntax validation via tree-sitter-java
- Reports Top-1, Top-5, Top-10, Top-100, MRR, Syntax Valid %, and Avg Latency
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import tree_sitter
import tree_sitter_java
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import BENCHMARKS, MAX_INPUT_LENGTH, MAX_TARGET_LENGTH
from pipeline.interactive_repair import (
    apply_line_patch,
    format_t5apr_input,
    list_available_checkpoints,
    load_benchmark_bugs,
)

RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = RESULTS_ROOT / "cache"
ADAPTERS_ROOT = PROJECT_ROOT / "models" / "lora_dpo_adapters"
ALL_BENCHMARKS = ["QuixBugs-Python", "QuixBugs-Java", "Bears"]

_JAVA_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_java.language()))

# (name, mode_tag, use_slicing, use_dpo, ckpt_names_mode)
CONFIGS: list[tuple[str, str, bool, bool, str]] = [
    ("Config A (Base 1-Ckpt)", "noslice_base", False, False, "single"),
    ("Config B (+Slicing)", "slice_base", True, False, "single"),
    ("Config C (+LoRA-DPO v2)", "noslice_dpo", False, True, "single"),
    ("Config D (Slicing + DPO v2)", "slice_dpo", True, True, "single"),
    ("Config E (Proposed 5-Ckpt DPO)", "slice_dpo", True, True, "all5"),
]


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


def load_5ckpt_baseline(benchmark: str) -> tuple[set[str], dict[str, float | int]] | tuple[None, None]:
    path = RESULTS_ROOT / benchmark / "outputs-multi" / "validated_reranked_candidates_100.jsonl"
    if not path.exists():
        return None, None

    by_bug: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            by_bug.setdefault(str(row["bugid"]), []).append(row)

    total = len(by_bug)
    if total == 0:
        return None, None

    top1 = top5 = top10 = top100 = 0
    rr_sum = 0.0
    parsable_rates: list[float] = []
    for rows in by_bug.values():
        rows.sort(key=lambda r: int(r.get("rank", 999999)))
        p_rank = next(
            (i + 1 for i, r in enumerate(rows) if r.get("plausible") or r.get("exact_match")),
            -1,
        )
        if 1 <= p_rank <= 1:
            top1 += 1
        if 1 <= p_rank <= 5:
            top5 += 1
        if 1 <= p_rank <= 10:
            top10 += 1
        if 1 <= p_rank <= 100:
            top100 += 1
        if p_rank > 0:
            rr_sum += 1.0 / p_rank
        if rows:
            parsable_rates.append(sum(1 for r in rows if r.get("parsable", True)) / len(rows))

    summary = {
        "total": total,
        "top1": top1,
        "top5": top5,
        "top10": top10,
        "top100": top100,
        "mrr": rr_sum / total,
        "syntax_rate": (sum(parsable_rates) / len(parsable_rates)) if parsable_rates else 1.0,
        "avg_latency": float("nan"),
    }
    return set(by_bug.keys()), summary


def load_quixbugs_python_metadata() -> dict[str, dict]:
    meta_path = PROJECT_ROOT / "generated_assets" / "QuixBugs-Python" / "QuixBugs_Python.jsonl"
    meta: dict[str, dict] = {}
    with open(meta_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for bid, hunks in obj.items():
                if hunks:
                    meta[bid] = hunks[0]
    return meta


def generate_for_checkpoint_cached(
    benchmark: str,
    mode_tag: str,
    ckpt_path: Path,
    bug_items: list[tuple[str, dict[str, str]]],
    use_slicing: bool,
    use_dpo: bool,
    beam_size: int = 100,
    batch_size: int = 2,
) -> dict[str, dict]:
    """Generate 100 beams per bug for one checkpoint (with JSONL disk cache)."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_ROOT / f"{benchmark}_{mode_tag}_{ckpt_path.name}.jsonl"

    if cache_file.exists():
        cached: dict[str, dict] = {}
        with open(cache_file, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                cached[row["bug_id"]] = row
        if all(bid in cached for bid, _ in bug_items):
            print(f"[CACHE] Reusing {cache_file.name}", flush=True)
            return cached

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_path), torch_dtype=dtype).to(device)
    if use_dpo:
        adapter_dir = ADAPTERS_ROOT / ckpt_path.name
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Missing LoRA-DPO adapter: {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    eos_tok = tokenizer.eos_token or "</s>"
    unk_tok = tokenizer.unk_token or "<unk>"

    prompts: list[str] = []
    for _, bug in bug_items:
        bline_num = int(bug["buggy_line_num"])
        lines = bug["code"].splitlines()
        orig_line = lines[bline_num - 1] if 1 <= bline_num <= len(lines) else ""
        prompts.append(
            format_t5apr_input(
                orig_line,
                bug["code"],
                bug["language"],
                eos_token=eos_tok,
                unk_token=unk_tok,
                buggy_line_number=bline_num,
                use_slicing=use_slicing,
                max_slice_tokens=450,
                tokenizer=tokenizer,
            )
        )

    results: dict[str, dict] = {}
    t_start = time.perf_counter()
    for start in range(0, len(bug_items), batch_size):
        batch_items = bug_items[start : start + batch_size]
        batch_prompts = prompts[start : start + batch_size]

        b_t0 = time.perf_counter()
        encoded = tokenizer(
            batch_prompts,
            padding="longest",
            truncation=True,
            max_length=MAX_INPUT_LENGTH,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=beam_size,
                num_return_sequences=beam_size,
                early_stopping=True,
                max_length=MAX_TARGET_LENGTH,
                output_scores=True,
                return_dict_in_generate=True,
            )

        decoded = tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
        scores = outputs.sequences_scores.cpu().tolist()
        per_bug_dt = (time.perf_counter() - b_t0) / len(batch_items)

        del outputs, input_ids, attention_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for i, (bug_id, _) in enumerate(batch_items):
            cands = decoded[i * beam_size : (i + 1) * beam_size]
            c_scores = scores[i * beam_size : (i + 1) * beam_size]
            results[bug_id] = {
                "bug_id": bug_id,
                "candidates": cands,
                "scores": c_scores,
                "latency_sec": per_bug_dt,
            }

        done = min(start + batch_size, len(bug_items))
        if done % 10 < batch_size or done == len(bug_items):
            print(
                f"[GEN] {benchmark} | {mode_tag} | {ckpt_path.name} | {done}/{len(bug_items)} "
                f"({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

    with open(cache_file, "w", encoding="utf-8") as fh:
        for bug_id, _ in bug_items:
            fh.write(json.dumps(results[bug_id]) + "\n")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def merge_and_dedup(
    bug_id: str,
    orig_line: str,
    per_ckpt_results: list[dict[str, dict]],
) -> tuple[list[tuple[str, float]], float]:
    """Merge candidates across checkpoints, remove no-ops, deduplicate keeping max score."""
    best_by_norm: dict[str, tuple[str, float]] = {}
    orig_norm = _norm(orig_line)
    total_latency = 0.0

    for ckpt_map in per_ckpt_results:
        entry = ckpt_map[bug_id]
        total_latency += float(entry["latency_sec"])
        for seq, score in zip(entry["candidates"], entry["scores"]):
            seq_clean = seq.strip()
            norm_seq = _norm(seq_clean)
            if norm_seq == orig_norm:
                continue
            if norm_seq not in best_by_norm or score > best_by_norm[norm_seq][1]:
                best_by_norm[norm_seq] = (seq_clean, float(score))

    merged = sorted(best_by_norm.values(), key=lambda x: x[1], reverse=True)
    return merged, total_latency


def run_quixbugs_python_test(
    work_dir: Path,
    bug_id: str,
    patched_line: str,
    bug_line: int,
    bug_len: int,
    indent: str,
    orig_lines: list[str],
    timeout: float = 1.5,
) -> bool:
    target_file = work_dir / "python_programs" / f"{bug_id}.py"
    test_file = work_dir / "python_testcases" / f"test_{bug_id}.py"
    if not target_file.exists() or not test_file.exists():
        return False

    new_lines = list(orig_lines)
    if bug_len == 0:
        new_lines.insert(bug_line, indent + patched_line + "\n")
    else:
        new_lines[bug_line - 1 : (bug_line - 1) + bug_len] = [indent + patched_line + "\n"]

    target_file.write_text("".join(new_lines), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-x", str(test_file)],
            cwd=str(work_dir),
            capture_output=True,
            timeout=timeout,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def evaluate_benchmark(
    all_ckpts: list[Path],
    benchmark: str,
    beam_size: int = 100,
    batch_size: int = 8,
) -> tuple[dict[str, dict[str, float | int]], dict[str, float | int] | None]:
    bugs = load_benchmark_bugs(benchmark)
    baseline_ids, baseline_summary = load_5ckpt_baseline(benchmark)

    bug_items = list(bugs.items())
    if baseline_ids is not None:
        bug_items = [(bid, b) for bid, b in bug_items if bid in baseline_ids]

    newest_ckpt = all_ckpts[-1]

    # Outer-loop generation: load each checkpoint once per mode
    mode_cache: dict[tuple[str, str], dict[str, dict]] = {}
    for _, mode_tag, use_slicing, use_dpo, ckpt_mode in CONFIGS:
        ckpts_to_run = all_ckpts if ckpt_mode == "all5" else [newest_ckpt]
        for ckpt_path in ckpts_to_run:
            key = (mode_tag, ckpt_path.name)
            if key not in mode_cache:
                mode_cache[key] = generate_for_checkpoint_cached(
                    benchmark=benchmark,
                    mode_tag=mode_tag,
                    ckpt_path=ckpt_path,
                    bug_items=bug_items,
                    use_slicing=use_slicing,
                    use_dpo=use_dpo,
                    beam_size=beam_size,
                    batch_size=batch_size,
                )

    qb_py_meta = load_quixbugs_python_metadata() if benchmark == "QuixBugs-Python" else {}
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

    csv_rows: list[dict] = []
    summary_by_cfg: dict[str, dict[str, float | int]] = {}
    pytest_cache: dict[tuple[str, str], bool] = {}

    try:
        for cfg_name, mode_tag, _, _, ckpt_mode in CONFIGS:
            ckpts_used = all_ckpts if ckpt_mode == "all5" else [newest_ckpt]
            per_ckpt_maps = [mode_cache[(mode_tag, c.name)] for c in ckpts_used]

            top1 = top5 = top10 = top100 = 0
            rr_sum = 0.0
            syntax_rates: list[float] = []
            latencies: list[float] = []

            for idx, (bug_id, bug) in enumerate(bug_items, start=1):
                lines = bug["code"].splitlines()
                bline_num = int(bug["buggy_line_num"])
                orig_line = lines[bline_num - 1] if 1 <= bline_num <= len(lines) else ""
                gt_norm = _norm(bug["added_lines"])
                lang = bug["language"]

                merged, total_dt = merge_and_dedup(bug_id, orig_line, per_ckpt_maps)
                top_cands = merged[:100]

                em_rank = -1
                for r_idx, (patch_str, _) in enumerate(top_cands, start=1):
                    if _norm(patch_str) == gt_norm:
                        em_rank = r_idx
                        break

                syntax_flags: list[bool] = []
                for patch_str, _ in top_cands:
                    patched_prog = apply_line_patch(lines, bline_num - 1, patch_str)
                    if lang == "Python":
                        syntax_flags.append(is_python_syntax_valid(patched_prog))
                    else:
                        syntax_flags.append(is_java_syntax_valid(patched_prog))

                plausible_rank = em_rank
                if benchmark == "QuixBugs-Python" and qb_work_dir is not None and bug_id in qb_py_meta:
                    hunk = qb_py_meta[bug_id]
                    bug_line, bug_len = hunk["removed_line_numbers_range"]
                    added_raw = hunk.get("added_lines", "")
                    indent = added_raw[: len(added_raw) - len(added_raw.lstrip(" \t"))]
                    src_file = qb_work_dir / "python_programs" / f"{bug_id}.py"
                    if src_file.exists():
                        orig_lines = src_file.read_text(encoding="utf-8").splitlines(keepends=True)
                        try:
                            for r_idx, ((patch_str, _), syn_ok) in enumerate(zip(top_cands, syntax_flags), start=1):
                                if not syn_ok:
                                    continue
                                if _norm(patch_str) == gt_norm:
                                    plausible_rank = r_idx
                                    break
                                ckey = (bug_id, _norm(patch_str))
                                if ckey in pytest_cache:
                                    passed = pytest_cache[ckey]
                                else:
                                    passed = run_quixbugs_python_test(
                                        qb_work_dir,
                                        bug_id,
                                        patch_str,
                                        bug_line,
                                        bug_len,
                                        indent,
                                        orig_lines,
                                        timeout=1.5,
                                    )
                                    pytest_cache[ckey] = passed
                                if passed:
                                    plausible_rank = r_idx
                                    break
                        finally:
                            src_file.write_text("".join(orig_lines), encoding="utf-8")

                t1 = int(1 <= plausible_rank <= 1)
                t5 = int(1 <= plausible_rank <= 5)
                t10 = int(1 <= plausible_rank <= 10)
                t100 = int(1 <= plausible_rank <= 100)

                top1 += t1
                top5 += t5
                top10 += t10
                top100 += t100
                if plausible_rank > 0:
                    rr_sum += 1.0 / plausible_rank
                latencies.append(total_dt)

                syn_rate = (sum(1 for ok in syntax_flags if ok) / len(syntax_flags)) if syntax_flags else 0.0
                syntax_rates.append(syn_rate)

                csv_rows.append(
                    {
                        "bug_id": bug_id,
                        "config": cfg_name,
                        "exact_match_rank": em_rank,
                        "plausible_rank": plausible_rank,
                        "top1_fix": t1,
                        "top5_fix": t5,
                        "top10_fix": t10,
                        "top100_fix": t100,
                        "syntax_valid_rate": round(syn_rate, 4),
                        "latency_sec": round(total_dt, 4),
                    }
                )

                if idx % 10 == 0 or idx == len(bug_items):
                    print(
                        f"[EVAL] {benchmark} | {cfg_name} | {idx}/{len(bug_items)} | "
                        f"Top1={top1} Top5={top5} Top10={top10} Top100={top100}",
                        flush=True,
                    )

            n = len(bug_items)
            summary_by_cfg[cfg_name] = {
                "total": n,
                "top1": top1,
                "top5": top5,
                "top10": top10,
                "top100": top100,
                "mrr": (rr_sum / n) if n else 0.0,
                "syntax_rate": (sum(syntax_rates) / n) if n else 0.0,
                "avg_latency": (sum(latencies) / n) if n else 0.0,
            }
    finally:
        if qb_work_tmp is not None:
            qb_work_tmp.cleanup()

    out_csv = RESULTS_ROOT / f"ablation_v2_{benchmark}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "bug_id",
        "config",
        "exact_match_rank",
        "plausible_rank",
        "top1_fix",
        "top5_fix",
        "top10_fix",
        "top100_fix",
        "syntax_valid_rate",
        "latency_sec",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"[EVAL] Saved {out_csv}", flush=True)
    return summary_by_cfg, baseline_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast outer-loop T5APR ablation.")
    parser.add_argument("--beam_size", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS)
    args = parser.parse_args()

    all_ckpts = list_available_checkpoints()
    if not all_ckpts:
        raise FileNotFoundError("No checkpoints found in models/checkpoints/")

    all_summaries: dict[str, dict[str, dict[str, float | int]]] = {}
    all_baselines: dict[str, dict[str, float | int] | None] = {}

    for bname in args.benchmarks:
        summary, base5 = evaluate_benchmark(
            all_ckpts=all_ckpts,
            benchmark=bname,
            beam_size=args.beam_size,
            batch_size=args.batch_size,
        )
        all_summaries[bname] = summary
        all_baselines[bname] = base5

    print("\n## Ablation v2 Summary Table\n")
    print("| Benchmark | Configuration | Bugs | Top-1 | Top-5 | Top-10 | Top-100 | MRR | Syntax Valid | Avg Latency |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bname in args.benchmarks:
        for cfg_name, _, _, _, ckpt_mode in CONFIGS:
            if ckpt_mode == "all5" and all_baselines[bname] is not None:
                b5 = all_baselines[bname]
                print(
                    f"| {bname} | Baseline 5-Ckpt (Disk) | {b5['total']} | "
                    f"{b5['top1']} | {b5['top5']} | {b5['top10']} | {b5['top100']} | "
                    f"{b5['mrr']:.4f} | {b5['syntax_rate']*100:.1f}% | - |"
                )
            s = all_summaries[bname][cfg_name]
            print(
                f"| {bname} | {cfg_name} | {s['total']} | "
                f"{s['top1']} | {s['top5']} | {s['top10']} | {s['top100']} | "
                f"{s['mrr']:.4f} | {s['syntax_rate']*100:.1f}% | {s['avg_latency']:.2f}s |"
            )


if __name__ == "__main__":
    main()
