"""Cost-Aware Preference-Calibrated Hybrid APR Cascade.

Stage 1: Fast specialist (T5APR checkpoint-290500 + LoRA-DPO + AST Slicing + Static Filter)
Gate:    Normalized uncertainty U(x) in [0, 1] from margin, syntax/arity drop ratio, and truncation
Stage 2: Local compact reasoning LLM (Qwen/Qwen2.5-Coder-1.5B-Instruct in bfloat16)
         with progressive context expansion (up to 2048 tokens) and diagnostic handoff.
"""

from __future__ import annotations

import gc
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline.interactive_repair import (
    InteractiveT5APR,
    PatchCandidate,
    PipelineTrace,
    check_python_syntax,
    filter_valid_candidates,
    is_java_syntax_valid,
)

QWEN_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@dataclass
class CascadeResult:
    """Output from running the 2-stage Hybrid APR Cascade."""

    repaired_code: str
    explanation: str
    uncertainty: float
    escalated: bool
    stage1_latency: float
    stage2_latency: float
    total_latency: float
    stage1_candidates: list[PatchCandidate]
    trace: Optional[PipelineTrace]


def compute_stage1_uncertainty(
    candidates: list[PatchCandidate],
    trace: Optional[PipelineTrace],
) -> float:
    """Compute normalized Stage 1 uncertainty U(x) in [0, 1].

    Combines:
    - margin_unc: exp(-3 * (s1 - s2)) from top-2 surviving log-scores
    - syntax_invalid_ratio: 1 - surviving_count / max(1, total_generated)
    - truncation_ratio: 1 - final_token_count / max(1, raw_token_count) when sliced
    """
    if not candidates or (trace is not None and trace.surviving_count == 0):
        return 1.0

    if candidates[0].test_passed is True:
        return 0.0
    if candidates[0].test_passed is False:
        return 1.0

    if len(candidates) >= 2:
        margin = max(0.0, float(candidates[0].score) - float(candidates[1].score))
        margin_unc = math.exp(-3.0 * margin)
    else:
        margin_unc = 0.5

    if trace is not None:
        syntax_invalid_ratio = 1.0 - (trace.surviving_count / max(1, trace.total_generated))
        truncation_ratio = (
            1.0 - (trace.final_token_count / max(1, trace.raw_token_count))
            if trace.slicing_applied
            else 0.0
        )
    else:
        syntax_invalid_ratio = 0.0
        truncation_ratio = 0.0

    u = 0.5 * margin_unc + 0.3 * syntax_invalid_ratio + 0.2 * truncation_ratio
    return max(0.0, min(1.0, u))


def extract_code_and_explanation(raw_text: str) -> tuple[str, str]:
    """Extract the repaired code block FIRST and any remaining bullet explanation.

    Handles both closed ```lang ... ``` blocks and unclosed blocks (if generation
    hit max_new_tokens). Never dumps markdown prose into repaired_code.
    """
    closed = re.search(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", raw_text, re.DOTALL)
    if closed:
        code = closed.group(1).strip()
        remainder = (raw_text[: closed.start()] + raw_text[closed.end() :]).strip()
        return code, remainder

    unclosed = re.search(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*)", raw_text, re.DOTALL)
    if unclosed:
        code = unclosed.group(1)
        # Strip any trailing markdown heading if prose started without closing fence
        code = re.split(r"\n#{1,6}\s+", code, maxsplit=1)[0].strip()
        return code, ""

    return "", raw_text.strip()


def _is_syntax_valid_for_lang(code: str, language: str) -> bool:
    if not code.strip():
        return False
    if language == "Python":
        ok, _, _ = check_python_syntax(code)
        return ok
    if language == "Java":
        return is_java_syntax_valid(code)
    return True


class QwenStage2Repairer:
    """Local Qwen2.5-Coder-1.5B-Instruct Stage 2 repair & reasoning model."""

    def __init__(self, model_id: str = QWEN_MODEL_ID) -> None:
        self.model_id = model_id
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        ).to(device)
        self.model.eval()

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def repair(
        self,
        full_code: str,
        language: str,
        buggy_line_number: Optional[int] = None,
        stage1_top_patch: str = "",
        diagnostic_note: str = "",
        max_new_tokens: int = 512,
        include_explanation: bool = False,
    ) -> tuple[str, str, float]:
        """Run Stage 2 repair with progressive context expansion (up to 2048 tokens) & diagnostic handoff."""
        self.load()
        assert self.tokenizer is not None and self.model is not None

        # Progressive Context Expansion: keep full enclosing method up to 2048 tokens
        tok_ids = self.tokenizer.encode(full_code, add_special_tokens=False)
        if len(tok_ids) > 2048:
            context_code = self.tokenizer.decode(tok_ids[:2048], skip_special_tokens=True)
        else:
            context_code = full_code

        handoff_parts: list[str] = []
        if buggy_line_number is not None:
            handoff_parts.append(f"Suspected buggy line: {buggy_line_number}.")
        if stage1_top_patch:
            handoff_parts.append(
                f"Stage 1 (fast specialist) attempted `{stage1_top_patch.strip()}`, "
                "which was uncertain or failed verification; do NOT repeat a broken edit."
            )
        if diagnostic_note:
            handoff_parts.append(f"Diagnostic signal: {diagnostic_note}")
        handoff_text = ("\n" + "\n".join(handoff_parts) + "\n") if handoff_parts else ""

        lang_tag = language.lower()
        if include_explanation:
            instr = (
                f"Fix the bug in this {language} function/method. Follow this exact order:\n"
                f"1. FIRST, output the complete repaired {language} function inside a single ```{lang_tag} ... ``` code block.\n"
                "2. THEN, provide a concise 3-bullet explanation (**Root Cause**, **Fix Mechanism**, **Edge Cases**) "
                "strictly describing the exact line(s) changed."
            )
        else:
            instr = (
                f"Fix the bug in this {language} function/method. "
                f"Output ONLY the complete repaired {language} function inside a single ```{lang_tag} ... ``` code block."
            )

        messages = [
            {
                "role": "system",
                "content": f"You are an expert {language} Automated Program Repair assistant.",
            },
            {
                "role": "user",
                "content": f"{instr}{handoff_text}\n```{lang_tag}\n{context_code}\n```",
            },
        ]

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        device = next(self.model.parameters()).device
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(device)
        effective_max_tokens = min(max_new_tokens, 280) if device.type == "cpu" else max_new_tokens

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=effective_max_tokens,
                do_sample=False,
            )
        latency = time.perf_counter() - t0

        gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
        raw_out = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        repaired_code, explanation = extract_code_and_explanation(raw_out)
        return repaired_code, explanation, latency


class HybridAPRCascade:
    """2-stage Cost-Aware Preference-Calibrated Hybrid APR Cascade."""

    def __init__(
        self,
        stage1_engine: InteractiveT5APR,
        stage2_repairer: Optional[QwenStage2Repairer] = None,
        tau: float = 0.45,
    ) -> None:
        self.stage1 = stage1_engine
        self.stage2 = stage2_repairer or QwenStage2Repairer()
        self.tau = tau

    def _offload_stage1_to_cpu(self) -> None:
        for mdl in self.stage1._models.values():
            mdl.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _restore_stage1_to_device(self) -> None:
        for mdl in self.stage1._models.values():
            mdl.to(self.stage1.device)

    def repair(
        self,
        program: str,
        language: str,
        target_line: Optional[int] = None,
        beam_size: int = 25,
        test_code: str = "",
        error_text: str = "",
        include_explanation: bool = True,
    ) -> CascadeResult:
        self._restore_stage1_to_device()
        loc_mode = "Target Specific Line" if target_line is not None else "Smart Auto-Scan"
        cands, diag, s1_dt = self.stage1.repair_program(
            program=program,
            language=language,
            mode=loc_mode,
            target_line=target_line,
            beam_size=beam_size,
            num_return_per_line=beam_size,
            test_code=test_code,
            error_text=error_text,
            use_slicing=True,
            use_dpo_adapter=True,
        )
        trace = self.stage1.last_trace
        if cands:
            cands = filter_valid_candidates(cands, language, trace=trace)

        u = compute_stage1_uncertainty(cands, trace)
        if self.tau > 0.0 and (self.tau >= 1.0 or u <= self.tau) and cands:
            best = cands[0]
            return CascadeResult(
                repaired_code=best.patched_program,
                explanation=best.structural_reasoning,
                uncertainty=u,
                escalated=False,
                stage1_latency=s1_dt,
                stage2_latency=0.0,
                total_latency=s1_dt,
                stage1_candidates=cands,
                trace=trace,
            )

        # VRAM safety: offload Stage 1 before loading/running Stage 2 on CUDA
        self._offload_stage1_to_cpu()
        s1_top = cands[0].patched_line if cands else ""
        diag_note = diag.error_message if diag and diag.error_message else ""
        repaired_code, explanation, s2_dt = self.stage2.repair(
            full_code=program,
            language=language,
            buggy_line_number=cands[0].line_number if cands else target_line,
            stage1_top_patch=s1_top,
            diagnostic_note=diag_note,
            max_new_tokens=512,
            include_explanation=include_explanation,
        )
        self.stage2.unload()

        if not _is_syntax_valid_for_lang(repaired_code, language):
            fallback_code = cands[0].patched_program if cands else program
            fallback_note = f"[Stage2 Fallback] Empty or {language} syntax-invalid Stage 2 output; kept Stage 1 best."
            if trace is not None:
                trace.dropped_examples = (trace.dropped_examples + [fallback_note])[:3]
            final_code = fallback_code
            final_expl = (
                f"{fallback_note}\n\n{cands[0].structural_reasoning}"
                if cands
                else fallback_note
            )
        else:
            final_code = repaired_code
            final_expl = explanation

        return CascadeResult(
            repaired_code=final_code,
            explanation=final_expl,
            uncertainty=u,
            escalated=True,
            stage1_latency=s1_dt,
            stage2_latency=s2_dt,
            total_latency=s1_dt + s2_dt,
            stage1_candidates=cands,
            trace=trace,
        )
