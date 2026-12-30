"""Fine-tune a LoRA-DPO adapter on CodeT5 checkpoint-290500 using trl==0.8.6."""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "checkpoint-290500"
DATA_PATH = PROJECT_ROOT / "data" / "dpo_train_v2.jsonl"
CHECKPOINT_OUT = PROJECT_ROOT / "models" / "lora_dpo_checkpoints"
ADAPTER_OUT = PROJECT_ROOT / "models" / "lora_dpo_adapter"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"DPO dataset not found: {DATA_PATH}")
    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {BASE_CHECKPOINT}")

    raw_ds = load_dataset("json", data_files=str(DATA_PATH), split="train")
    split_ds = raw_ds.train_test_split(test_size=0.05, seed=42)
    train_ds = split_ds["train"]
    eval_ds = split_ds["test"]
    print(f"[DPO] Train examples: {len(train_ds)} | Eval examples: {len(eval_ds)}")

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_CHECKPOINT))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(BASE_CHECKPOINT),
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
        output_dir=str(CHECKPOINT_OUT),
        bf16=True,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=3e-5,
        num_train_epochs=2,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="epoch",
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

    ADAPTER_OUT.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(ADAPTER_OUT))
    tokenizer.save_pretrained(str(ADAPTER_OUT))

    print("\n=== Training & Eval Log History ===")
    for entry in trainer.state.log_history:
        step = entry.get("step")
        if "loss" in entry or "eval_loss" in entry:
            keys = [
                k
                for k in (
                    "loss",
                    "eval_loss",
                    "rewards/accuracies",
                    "eval_rewards/accuracies",
                    "rewards/margins",
                    "eval_rewards/margins",
                )
                if k in entry
            ]
            summary = " | ".join(f"{k}={entry[k]:.4f}" for k in keys)
            print(f"step={step} | {summary}")

    saved_files = [p.name for p in ADAPTER_OUT.iterdir()]
    print(f"\n[DPO] Adapter saved to {ADAPTER_OUT}: {saved_files}")


if __name__ == "__main__":
    main()
