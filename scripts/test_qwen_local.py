"""Quick sanity check for Qwen/Qwen2.5-Coder-1.5B-Instruct in bfloat16 on CUDA."""

from __future__ import annotations

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

BUGGY_CODE = """def sum_positive(nums):
    total = 0
    for n in nums:
        if n > 0:
            total -= n
    return total
"""


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this sanity check.")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    load_time = time.perf_counter() - t0

    messages = [
        {
            "role": "system",
            "content": "You are a concise Python debugging assistant.",
        },
        {
            "role": "user",
            "content": (
                "Fix the bug in this Python function and provide:\n"
                "1. The fixed Python function.\n"
                "2. A concise 3-bullet explanation (Root Cause, Fix Mechanism, Edge Cases).\n\n"
                f"```python\n{BUGGY_CODE}```"
            ),
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to("cuda")

    t_gen0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
        )
    gen_time = time.perf_counter() - t_gen0

    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

    print(f"Model Load Time : {load_time:.2f}s")
    print(f"Peak GPU VRAM   : {peak_vram_gb:.2f} GB")
    print(f"Generation Time : {gen_time:.2f}s")
    print("\n=== Raw Model Output ===")
    print(raw_output)


if __name__ == "__main__":
    main()
