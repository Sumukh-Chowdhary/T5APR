"""Build a balanced Python + Java DPO preference dataset (data/dpo_train.jsonl).

Mines hard negatives from CodeT5 checkpoint-290500 (bfloat16, beam_size=10)
on local CoCoNuT examples while guaranteeing zero overlap with QuixBugs or Bears.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MAX_INPUT_LENGTH, MAX_TARGET_LENGTH
from pipeline.interactive_repair import format_t5apr_input, list_available_checkpoints

COCONUT_FILES = {
    "Python": PROJECT_ROOT / "data" / "CoCoNuT" / "CoCoNuT_Preprocessed" / "python2010.jsonl",
    "Java": PROJECT_ROOT / "data" / "CoCoNuT" / "CoCoNuT_Preprocessed" / "java2006.jsonl",
}
BENCHMARK_META_FILES = [
    PROJECT_ROOT / "generated_assets" / "QuixBugs-Python" / "QuixBugs_Python.jsonl",
    PROJECT_ROOT / "generated_assets" / "QuixBugs-Java" / "QuixBugs_Java.jsonl",
    PROJECT_ROOT / "generated_assets" / "Bears" / "Bears.jsonl",
]
OUTPUT_PATH = PROJECT_ROOT / "data" / "dpo_train_v2.jsonl"


def _norm(text: str) -> str:
    return " ".join(text.split())


def load_benchmark_exclusions() -> set[str]:
    """Collect normalized benchmark snippets to guarantee zero train/test overlap."""
    exclusions: set[str] = set()
    for path in BENCHMARK_META_FILES:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for hunks in record.values():
                    for h in hunks:
                        rem = _norm(h.get("removed_lines", ""))
                        add = _norm(h.get("added_lines", ""))
                        ctx = _norm(h.get("source_context", ""))
                        if rem:
                            exclusions.add(rem)
                        if rem and add:
                            exclusions.add(f"{rem}||{add}")
                        if ctx:
                            exclusions.add(ctx)
    return exclusions


def _java_semicolons_outside_for(text: str) -> int:
    """Count semicolons outside `for (...)` headers to reject multi-statement Java hunks."""
    stripped = text.strip()
    if stripped.startswith("for ") or stripped.startswith("for("):
        idx = stripped.find(")")
        if idx != -1:
            stripped = stripped[idx + 1 :]
    return stripped.count(";")


def sample_single_line_examples(
    jsonl_path: Path,
    language: str,
    exclusions: set[str],
    max_samples: int = 4000,
    max_eligible_scan: int = 40000,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Reservoir-sample clean single-line bug-fix pairs with real identifiers."""
    rng = random.Random(seed)
    reservoir: list[dict[str, str]] = []
    seen_pairs: set[str] = set()
    eligible_count = 0

    with open(jsonl_path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            rem = row.get("rem", "").strip()
            add = row.get("add", "").strip()
            ctx = row.get("context", "").strip()
            meta = row.get("meta", "").lower()

            if not rem or not add or not ctx:
                continue
            if "\n" in rem or "\n" in add or "\\n" in rem or "\\n" in add:
                continue
            if len(rem) > 150 or len(add) > 150:
                continue
            if language == "Java" and (
                _java_semicolons_outside_for(rem) > 1 or _java_semicolons_outside_for(add) > 1
            ):
                continue
            if "quixbugs" in meta or "bears" in meta:
                continue
            if "VAR_1" in rem or "METHOD_1" in rem:
                continue

            norm_rem = _norm(rem)
            norm_add = _norm(add)
            norm_ctx = _norm(ctx)
            if norm_rem == norm_add:
                continue
            if norm_rem in exclusions or norm_ctx in exclusions or f"{norm_rem}||{norm_add}" in exclusions:
                continue

            dedup_key = f"{norm_rem}||{norm_add}"
            if dedup_key in seen_pairs:
                continue
            seen_pairs.add(dedup_key)

            item = {
                "buggy_line": rem,
                "fixed_line": add,
                "full_code": ctx,
                "language": language,
            }
            eligible_count += 1
            if len(reservoir) < max_samples:
                reservoir.append(item)
            else:
                j = rng.randrange(eligible_count)
                if j < max_samples:
                    reservoir[j] = item
            if eligible_count >= max_eligible_scan:
                break

    return reservoir


def find_buggy_line_number(full_code: str, buggy_line: str) -> int:
    target = _norm(buggy_line)
    for idx, line in enumerate(full_code.splitlines(), start=1):
        if target in _norm(line):
            return idx
    return 1


def mine_hard_negatives(
    samples_by_lang: dict[str, list[dict[str, str]]],
    target_per_lang: int = 1000,
    batch_size: int = 16,
) -> list[dict[str, str]]:
    """Run batched beam search (beam=10, ret=5) in bfloat16 and collect hard negatives."""
    ckpts = list_available_checkpoints()
    if not ckpts:
        raise FileNotFoundError("No checkpoints found in models/checkpoints/")
    newest_ckpt = ckpts[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    print(f"[DPO-DATA] Checkpoint: {newest_ckpt.name} | device: {device} | dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(newest_ckpt)
    model = AutoModelForSeq2SeqLM.from_pretrained(newest_ckpt, torch_dtype=dtype).to(device)
    model.eval()

    eos_tok = tokenizer.eos_token or "</s>"
    unk_tok = tokenizer.unk_token or "<unk>"

    triplets: list[dict[str, str]] = []
    t0 = time.perf_counter()

    for language, items in samples_by_lang.items():
        lang_count = 0
        total_batches = (len(items) + batch_size - 1) // batch_size

        for b_idx, start in enumerate(range(0, len(items), batch_size), start=1):
            if lang_count >= target_per_lang:
                break

            batch = items[start : start + batch_size]
            prompts = [
                format_t5apr_input(
                    it["buggy_line"],
                    it["full_code"],
                    language,
                    eos_token=eos_tok,
                    unk_token=unk_tok,
                    buggy_line_number=find_buggy_line_number(it["full_code"], it["buggy_line"]),
                    use_slicing=True,
                    max_slice_tokens=450,
                    tokenizer=tokenizer,
                )
                for it in batch
            ]

            encoded = tokenizer(
                prompts,
                padding="longest",
                truncation=True,
                max_length=MAX_INPUT_LENGTH,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            with torch.inference_mode():
                outputs = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    num_beams=10,
                    num_return_sequences=5,
                    early_stopping=True,
                    max_length=MAX_TARGET_LENGTH,
                )

            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)

            for i, it in enumerate(batch):
                if lang_count >= target_per_lang:
                    break
                preds = decoded[i * 5 : (i + 1) * 5]
                norm_chosen = _norm(it["fixed_line"])
                norm_buggy = _norm(it["buggy_line"])

                # Prefer highest-scoring wrong prediction that is also non-empty & non-noop
                rejected = None
                fallback_rejected = None
                for pred in preds:
                    p_clean = pred.strip()
                    p_norm = _norm(p_clean)
                    if not p_clean or p_norm == norm_chosen:
                        continue
                    if p_norm != norm_buggy:
                        rejected = p_clean
                        break
                    if fallback_rejected is None:
                        fallback_rejected = p_clean

                chosen_neg = rejected or fallback_rejected
                if chosen_neg is not None:
                    triplets.append(
                        {
                            "prompt": prompts[i],
                            "chosen": it["fixed_line"].strip(),
                            "rejected": chosen_neg,
                            "language": language,
                        }
                    )
                    lang_count += 1

            if b_idx % 20 == 0 or lang_count >= target_per_lang:
                print(
                    f"[DPO-DATA] {language}: batch {b_idx}/{total_batches} | "
                    f"triplets={lang_count}/{target_per_lang} | elapsed={time.perf_counter() - t0:.1f}s"
                )

    return triplets


def main() -> None:
    exclusions = load_benchmark_exclusions()
    print(f"[DPO-DATA] Loaded {len(exclusions)} benchmark exclusion signatures.")

    samples_by_lang: dict[str, list[dict[str, str]]] = {}
    for lang, path in COCONUT_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing local CoCoNuT file: {path}")
        samples = sample_single_line_examples(
            path, lang, exclusions, max_samples=4000, max_eligible_scan=40000, seed=42
        )
        print(f"[DPO-DATA] Sampled {len(samples)} {lang} candidates from {path.name}")
        samples_by_lang[lang] = samples

    triplets = mine_hard_negatives(samples_by_lang, target_per_lang=2500, batch_size=16)

    rng = random.Random(42)
    rng.shuffle(triplets)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
        for row in triplets:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    py_count = sum(1 for r in triplets if r["language"] == "Python")
    java_count = sum(1 for r in triplets if r["language"] == "Java")
    print(f"\n[DPO-DATA] Saved {len(triplets)} triplets to {OUTPUT_PATH} (Python={py_count}, Java={java_count})")

    print("\n=== Sample Triplets ===")
    for idx, sample in enumerate(triplets[:2], start=1):
        print(f"\n--- Sample {idx} ({sample['language']}) ---")
        print(f"prompt  : {sample['prompt'][:220]}...")
        print(f"chosen  : {sample['chosen']}")
        print(f"rejected: {sample['rejected']}")


if __name__ == "__main__":
    main()
