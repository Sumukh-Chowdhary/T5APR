"""
T5APR - Checkpoint Ensemble

Generates candidate patches from multiple saved CodeT5
checkpoints using beam search.

This module corresponds to Section 2.7:
    Checkpoint Ensemble

The ensemble does NOT train multiple models. Instead, it
loads multiple checkpoints produced during the training of
the same model and generates candidate patches from each
checkpoint.

For k checkpoints and t returned sequences per checkpoint:

    Total candidates = k x t
"""

from __future__ import annotations
import json
from collections import ChainMap, defaultdict
from itertools import chain
from pathlib import Path
import torch
from datasets import Dataset, concatenate_datasets
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

class CheckpointEnsemble:
    """
    Generates repair candidates using multiple CodeT5
    training checkpoints.

    Attributes:
        checkpoints_dir:
            Directory containing saved model checkpoints.

        output_dir:
            Directory where generated candidates are stored.

        model_name:
            Name of the trained T5APR model.

        prefix:
            Language-specific CodeT5 control token.

        bugs_metadata_file:
            Metadata file describing bugs and their hunks.

        max_input_length:
            Maximum number of input tokens.

        max_target_length:
            Maximum number of generated output tokens.

        min_target_length:
            Minimum generated sequence length.

        beam_size:
            Beam search size.

        num_return_sequences:
            Number of candidates returned for each input.

        batch_size:
            Generation batch size.

        num_checkpoints:
            Number of checkpoints used in the ensemble.

        device:
            CUDA device when available, otherwise CPU.

        tokenizer:
            CodeT5 tokenizer loaded from the first checkpoint.
    """
    def __init__(self, checkpoints_dir: Path, output_dir: Path, model_name: str, prefix: str, bugs_metadata_file: str, max_input_length: int = 512, max_target_length: int = 256, min_target_length: int = 0, beam_size: int = 100, num_return_sequences: int = 100, batch_size: int = 1, num_checkpoints: int = 5) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        self.prefix = prefix
        self.bugs_metadata_file = bugs_metadata_file
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.min_target_length = min_target_length
        self.beam_size = beam_size
        self.num_return_sequences = num_return_sequences
        self.batch_size = batch_size
        self.num_checkpoints = num_checkpoints
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            print(f"[ENSEMBLE] Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("[ENSEMBLE] WARNING: CUDA is not available — running on CPU. "
                  "This will be extremely slow for beam_size=100 generation. "
                  "Run check_gpu.py to diagnose.")
        self.tokenizer = None

    def get_checkpoints(self) -> list[tuple[str, Path]]:
        """
        Retrieves and sorts checkpoints from the checkpoint
        directory.

        Only directories following the format:

            checkpoint-<number>

        are considered.
        """
        checkpoints: dict[str, Path] = {}
        for directory in self.checkpoints_dir.iterdir():
            if not directory.is_dir():
                continue
            name_parts = directory.name.split("-")
            if len(name_parts) == 2 and name_parts[0] == "checkpoint" and name_parts[1].isdigit():
                checkpoints[directory.name] = directory
        sorted_checkpoints = sorted(checkpoints.items(), key=lambda item: int(item[0].split("-")[1]))
        if not sorted_checkpoints:
            raise FileNotFoundError(f"No checkpoints found in {self.checkpoints_dir}")
        return sorted_checkpoints

    def load_test_input(self, input_dir: Path) -> Dataset:
        """
        Loads buggy lines and their associated context.

        The input format is:

            <language-prefix> <buggy-lines> : <context>

        The context is allowed to be empty.
        """
        input_dir = Path(input_dir)
        rem_file_path = input_dir / "rem.txt"
        context_file_path = input_dir / "context.txt"
        
        if not rem_file_path.exists():
            raise FileNotFoundError(f"Missing buggy source file: {rem_file_path}")
        if not context_file_path.exists():
            raise FileNotFoundError(f"Missing context file: {context_file_path}")
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer must be loaded before loading test input.")
            
        test_data = defaultdict(list)
        with open(rem_file_path, encoding="utf-8") as rem_file, open(context_file_path, encoding="utf-8") as context_file:
            for rem, context in zip(rem_file, context_file):
                source = f"{self.prefix} {rem.strip()} :"
                context = " ".join(context.split())
                test_input = f"{source} {context}".replace(self.tokenizer.eos_token, self.tokenizer.unk_token)
                test_data["inputs"].append(test_input)
                
        return Dataset.from_dict(test_data)

    def tokenize_data(self, examples):
        """
        Tokenizes inference inputs using the CodeT5 tokenizer.

        Long inputs are truncated to the model input limit
        rather than discarded.
        """
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer has not been initialized.")
        return self.tokenizer(examples["inputs"], padding="longest", truncation=True, max_length=self.max_input_length)

    def prepare_inputs(self, input_dir: Path) -> Dataset:
        """
        Loads and tokenizes the repair inputs.
        """
        test_dataset = self.load_test_input(input_dir)
        tokenized_dataset = test_dataset.map(self.tokenize_data, batched=True, remove_columns=test_dataset.column_names)
        tokenized_dataset.set_format("torch")
        return tokenized_dataset

    def generate_candidates(self, examples, model, checkpoint_name: str):
        """
        Generates candidate patches for a batch using one
        checkpoint.

        Beam search generates up to `num_return_sequences`
        candidates for each input.

        Sequence likelihood scores are retained for later
        patch ranking.
        """
        input_ids = examples["input_ids"].to(self.device)
        attention_mask = examples["attention_mask"].to(self.device)
        
        with torch.no_grad():
            # output_scores=True IS required — in this transformers version,
            # `sequences_scores` is only populated when output_scores=True
            # is passed (confirmed by the earlier KeyError).
            # low_memory=True was removed: it forces beam search into a
            # sequential mode that processes beams largely one at a time
            # instead of in parallel, which is what caused generation to
            # crawl to ~34s/example. fp16 model weights (see
            # generate_from_checkpoint) handle the memory savings instead,
            # without sacrificing GPU parallelism.
            outputs = model.generate(input_ids, attention_mask=attention_mask, num_beams=self.beam_size, early_stopping=True, max_length=self.max_target_length, min_length=self.min_target_length, num_return_sequences=self.num_return_sequences, output_scores=True, return_dict_in_generate=True)
            
        decoded_sequences = self.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
        sequences_scores = outputs["sequences_scores"].cpu().numpy()

        # Free intermediate GPU tensors promptly and clear the allocator's
        # cache periodically to reduce fragmentation over long-running
        # generation loops (thousands of examples per checkpoint).
        del outputs, input_ids, attention_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "checkpoint": [checkpoint_name] * len(decoded_sequences),
            "decoded_sequences": decoded_sequences,
            "sequences_scores": sequences_scores,
        }

    def generate_from_checkpoint(self, tokenized_dataset: Dataset, checkpoint_name: str, checkpoint_path: Path) -> Dataset:
        """
        Loads one checkpoint and generates candidate patches.
        """
        print(f"[ENSEMBLE] Generating from {checkpoint_name}...")
        # fp16 is a good fit here: the RTX 3050 (Ampere, compute capability
        # 8.6) has real Tensor Core FP16 throughput, unlike older
        # consumer Pascal cards (e.g. GTX 10-series) where FP16 is emulated
        # and much slower than FP32. On Ampere, fp16 both halves memory
        # (weights, activations, and the output_scores tensors) and keeps
        # generation fast, which is what let it OOM less without the
        # low_memory=True slowdown.
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path, torch_dtype=dtype).to(self.device)
        model.eval()
        
        results = tokenized_dataset.map(lambda examples: self.generate_candidates(examples, model, checkpoint_name), batched=True, batch_size=self.batch_size, remove_columns=tokenized_dataset.column_names)
        
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return results

    def generate(self, input_dir: Path) -> list[Dataset]:
        """
        Generates candidates from all selected checkpoints.

        For:

            k = num_checkpoints
            t = num_return_sequences

        the ensemble produces:

            k × t

        candidates per buggy hunk.
        """
        checkpoints = self.get_checkpoints()
        if len(checkpoints) < self.num_checkpoints:
            raise ValueError(f"Expected at least {self.num_checkpoints} checkpoints, but found {len(checkpoints)}.")
            
        selected_checkpoints = checkpoints[: self.num_checkpoints]
        self.tokenizer = AutoTokenizer.from_pretrained(selected_checkpoints[0][1])
        tokenized_dataset = self.prepare_inputs(input_dir)
        checkpoint_results = []
        
        for checkpoint_name, checkpoint_path in selected_checkpoints:
            results = self.generate_from_checkpoint(tokenized_dataset, checkpoint_name, checkpoint_path)
            checkpoint_results.append(results)
            
        return checkpoint_results

    def load_bug_metadata(self):
        """
        Loads bug and hunk metadata used to associate
        generated sequences with their original bug/hunk.
        """
        metadata_path = self.output_dir / self.bugs_metadata_file
        if not metadata_path.exists():
            raise FileNotFoundError(f"Bug metadata file not found: {metadata_path}")
            
        with open(metadata_path, encoding="utf-8") as metadata_file:
            metadata = [json.loads(line) for line in metadata_file]
            
        return ChainMap(*metadata[::-1])

    def build_bug_hunk_columns(self, bugs_metadata) -> dict[str, list]:
        """
        Creates bugid and hunk columns corresponding to
        generated candidate sequences.

        Each hunk receives `num_return_sequences`
        candidates for each checkpoint.
        """
        input_bugs_hunks = defaultdict(list)
        for bugid, hunks in bugs_metadata.items():
            input_bugs_hunks["bugid"] += [bugid] * (self.num_return_sequences * len(hunks))
            input_bugs_hunks["hunk"] += list(chain.from_iterable([i] * self.num_return_sequences for i in range(len(hunks))))
        return input_bugs_hunks

    def save_results(self, checkpoint_results: list[Dataset]) -> Path:
        """
        Combines the results generated by all checkpoints,
        associates them with bug/hunk identifiers, and saves
        the candidates as JSONL.
        """
        if not checkpoint_results:
            raise ValueError("No checkpoint results to save.")
            
        concatenated_results = concatenate_datasets(checkpoint_results)
        bugs_metadata = self.load_bug_metadata()
        input_bugs_hunks = self.build_bug_hunk_columns(bugs_metadata)
        
        for column_name, column_data in input_bugs_hunks.items():
            input_bugs_hunks[column_name] = column_data * len(checkpoint_results)
            
        if len(concatenated_results) != len(input_bugs_hunks["bugid"]):
            raise ValueError("Generated candidate count does not match bug/hunk metadata.")
            
        result = concatenated_results.add_column("bugid", input_bugs_hunks["bugid"]).add_column("hunk", input_bugs_hunks["hunk"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"sequences_{self.beam_size}.jsonl"
        result.to_json(output_path)
        print(f"[ENSEMBLE] Saved candidates: {output_path}")
        return output_path

    def run(self, input_dir: Path) -> Path:
        """
        Executes the complete checkpoint ensemble
        generation pipeline.

            1. Discover checkpoints
            2. Load tokenizer
            3. Load and tokenize buggy inputs
            4. Generate candidates from each checkpoint
            5. Combine checkpoint outputs
            6. Associate bug/hunk metadata
            7. Save candidates as JSONL
        """
        print("=" * 60)
        print("T5APR CHECKPOINT ENSEMBLE")
        print("=" * 60)
        checkpoint_results = self.generate(input_dir)
        output_path = self.save_results(checkpoint_results)
        print(f"[ENSEMBLE] Completed. Output: {output_path}")
        return output_path