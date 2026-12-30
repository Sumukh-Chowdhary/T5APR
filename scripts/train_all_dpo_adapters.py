"""Train LoRA-DPO adapters for the remaining 4 CodeT5 checkpoints on dpo_train_v2.jsonl."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_ROOT = PROJECT_ROOT / "models" / "checkpoints"
DATA_PATH = PROJECT_ROOT / "data" / "dpo_train_v2.jsonl"
ADAPTERS_ROOT = PROJECT_ROOT / "models" / "lora_dpo_adapters"
TMP_CKPTS_ROOT = PROJECT_ROOT / "models" / "lora_dpo_checkpoints"

TARGET_CHECKPOINTS = [
    "checkpoint-58100",
    "checkpoint-116200",
    "checkpoint-174300",
    "checkpoint-232400",
]


def train_one_checkpoint(ckpt_name: str, train_ds, eval_ds) -> dict[str, float | str]:
    ckpt_path = CHECKPOINTS_ROOT / ckpt_name
    out_dir = ADAPTERS_ROOT / ckpt_name
    tmp_dir = TMP_CKPTS_ROOT / ckpt_name

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing base checkpoint: {ckpt_path}")

    t0 = time.perf_counter()
    print(f"\n[ALL-DPO] Starting {ckpt_name}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(ckpt_path),
        torch_dtype=torch.bfloat16,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "v"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )

    training_args = TrainingArguments(
        output_dir=str(tmp_dir),
        bf16=True,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=3e-5,
        num_train_epochs=2,
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="no",
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        beta=0.1,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        max_length=512,
        max_prompt_length=450,
        peft_config=lora_config,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    elapsed = time.perf_counter() - t0
    row = {
        "checkpoint": ckpt_name,
        "eval_loss": float(eval_metrics.get("eval_loss", float("nan"))),
        "eval_acc": float(eval_metrics.get("eval_rewards/accuracies", float("nan"))),
        "eval_margin": float(eval_metrics.get("eval_rewards/margins", float("nan"))),
        "elapsed": elapsed,
    }
    print(
        f"[ALL-DPO SUMMARY] {row['checkpoint']} | eval_loss={row['eval_loss']:.4f} | "
        f"eval_rewards/accuracies={row['eval_acc']:.4f} | "
        f"eval_rewards/margins={row['eval_margin']:.4f} | elapsed={row['elapsed']:.1f}s",
        flush=True,
    )

    del trainer, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw_ds = load_dataset("json", data_files=str(DATA_PATH), split="train")
    split_ds = raw_ds.train_test_split(test_size=0.05, seed=42)
    train_ds = split_ds["train"]
    eval_ds = split_ds["test"]
    print(f"[ALL-DPO] Loaded {DATA_PATH.name}: train={len(train_ds)}, eval={len(eval_ds)}", flush=True)

    results: list[dict[str, float | str]] = []
    for ckpt_name in TARGET_CHECKPOINTS:
        results.append(train_one_checkpoint(ckpt_name, train_ds, eval_ds))

    print("\n## All 4 LoRA-DPO Adapters Summary\n")
    print("| Checkpoint | Eval Loss | Eval Rewards/Accuracies | Eval Rewards/Margins | Elapsed |")
    print("|---|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['checkpoint']} | {r['eval_loss']:.4f} | {r['eval_acc']:.4f} | "
            f"{r['eval_margin']:.4f} | {r['elapsed']:.1f}s |"
        )


if __name__ == "__main__":
    main()
