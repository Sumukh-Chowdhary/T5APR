"""
T5APR - Main Pipeline Entry Point

T5APR execution order:

    01. Checkpoint Ensemble
    02. Patch Generation / Candidate Processing
    03. Patch Validation
    04. Reranking
    05. Results

Important:
    generated_assets/ is preserved as the current input/metadata source.
    All NEW run artifacts are written under results/.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from datasets import Dataset

from config import (
    BATCH_SIZE,
    BEAM_SIZE,
    CHECKPOINTS_ROOT,
    GENERATED_ASSETS_ROOT,
    MAX_INPUT_LENGTH,
    MAX_TARGET_LENGTH,
    MIN_TARGET_LENGTH,
    MODEL_NAME,
    NUM_CHECKPOINTS,
    NUM_RETURN_SEQUENCES,
    RESULTS_ROOT,
    SLEEP_BETWEEN_CANDIDATES,
    VALIDATION_TIMEOUT,
    VALIDATION_WORKERS,
    BENCHMARKS,
    get_benchmark,
)

from pipeline.stage_01_checkpoint_ensemble import CheckpointEnsemble
from pipeline.stage_02_patch_generation import PatchGenerator
from pipeline.stage_03_validation import VALIDATORS
from pipeline.stage_04_reranking import PatchRanker
from pipeline.stage_05_results import ResultsGenerator


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def validate_global_setup() -> None:
    """Check project-level resources before any expensive stage starts."""
    print(f"[SETUP] Project root:     {Path.cwd().resolve()}")
    print(f"[SETUP] Checkpoints:      {CHECKPOINTS_ROOT}")
    print(f"[SETUP] Benchmarks:       {next(iter(BENCHMARKS.values())).benchmark_root.parent}")
    print(f"[SETUP] Generated assets: {GENERATED_ASSETS_ROOT}")
    print(f"[SETUP] Results root:     {RESULTS_ROOT}")

    if not CHECKPOINTS_ROOT.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found:\n{CHECKPOINTS_ROOT}"
        )

    if not GENERATED_ASSETS_ROOT.exists():
        raise FileNotFoundError(
            f"Generated-assets directory not found:\n{GENERATED_ASSETS_ROOT}"
        )


def validate_benchmark_inputs(benchmark_name: str):
    """Validate benchmark repo + the existing T5APR-generated inputs."""
    benchmark = get_benchmark(benchmark_name)

    if not benchmark.benchmark_root.exists():
        raise FileNotFoundError(
            f"Benchmark repository not found:\n{benchmark.benchmark_root}"
        )

    if not benchmark.generated_assets_root.exists():
        raise FileNotFoundError(
            f"Generated-assets directory not found:\n"
            f"{benchmark.generated_assets_root}"
        )

    required = [
        "rem.txt",
        "context.txt",
        benchmark.metadata_file,
    ]

    missing = [
        filename
        for filename in required
        if not (benchmark.generated_assets_root / filename).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing generated-assets inputs for {benchmark_name}:\n"
            + "\n".join(f"  - {filename}" for filename in missing)
        )

    return benchmark


def prepare_result_directory(benchmark) -> Path:
    """
    Create the benchmark-specific NEW results directory.

    generated_assets remains untouched.
    """
    result_dir = benchmark.results_root
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def prepare_ensemble_metadata(benchmark, result_dir: Path) -> Path:
    """
    CheckpointEnsemble expects the metadata file inside its output directory.

    We copy it from generated_assets into results/<benchmark>/ once.
    The source file is never modified.
    """
    source = benchmark.generated_assets_root / benchmark.metadata_file
    target = result_dir / benchmark.metadata_file

    if not target.exists():
        shutil.copy2(source, target)
        print(f"[SETUP] Metadata copied to results: {target}")

    return target


def run_stage_01(benchmark, result_dir: Path) -> Path:
    print_header("STAGE 01 — CHECKPOINT ENSEMBLE")

    output = result_dir / f"sequences_{BEAM_SIZE}.jsonl"

    if output.exists():
        print(f"[ENSEMBLE] Reusing: {output}")
        return output

    ensemble = CheckpointEnsemble(
        checkpoints_dir=CHECKPOINTS_ROOT,
        output_dir=result_dir,
        model_name=MODEL_NAME,
        prefix=benchmark.prefix,
        bugs_metadata_file=benchmark.metadata_file,
        max_input_length=MAX_INPUT_LENGTH,
        max_target_length=MAX_TARGET_LENGTH,
        min_target_length=MIN_TARGET_LENGTH,
        beam_size=BEAM_SIZE,
        num_return_sequences=NUM_RETURN_SEQUENCES,
        batch_size=BATCH_SIZE,
        num_checkpoints=NUM_CHECKPOINTS,
    )

    output = ensemble.run(input_dir=benchmark.generated_assets_root)
    print(f"[ENSEMBLE] Output: {output}")
    return output


def run_stage_02(
    benchmark,
    result_dir: Path,
    ensemble_output: Path,
) -> Path:
    print_header("STAGE 02 — PATCH GENERATION / CANDIDATE PROCESSING")

    output = result_dir / f"final_candidates_{BEAM_SIZE}.jsonl"

    if output.exists():
        print(f"[PATCH] Reusing: {output}")
        return output

    rem_path = benchmark.generated_assets_root / "rem.txt"
    add_path = benchmark.generated_assets_root / "add.txt"

    sources = rem_path.read_text(encoding="utf-8").splitlines()

    if add_path.exists():
        targets = add_path.read_text(encoding="utf-8").splitlines()
    else:
        targets = [""] * len(sources)

    if len(sources) != len(targets):
        raise ValueError(
            f"rem.txt and add.txt line counts differ for {benchmark.name}: "
            f"{len(sources)} vs {len(targets)}"
        )

    ensemble_df = pd.read_json(ensemble_output, lines=True)

    generator = PatchGenerator(
        output_size=NUM_RETURN_SEQUENCES,
        num_checkpoints=NUM_CHECKPOINTS,
    )

    processed = generator.process(
        ensemble_df,
        sources=sources,
        targets=targets,
    )

    generator.save(processed, output)

    print(f"[PATCH] Candidates: {len(processed)}")
    print(f"[PATCH] Output: {output}")

    return output


def run_stage_03(
    benchmark,
    result_dir: Path,
    final_candidates: Path,
) -> Path:
    print_header("STAGE 03 — PATCH VALIDATION")

    validator_cls = VALIDATORS.get(benchmark.name)

    if validator_cls is None:
        raise NotImplementedError(
            f"Validation is not implemented yet for {benchmark.name}."
        )

    validator = validator_cls(
        benchmark_root=benchmark.benchmark_root,
        candidate_file=final_candidates,
        metadata_file=result_dir / benchmark.metadata_file,
        output_dir=result_dir,
        beam_size=BEAM_SIZE,
        timeout=VALIDATION_TIMEOUT,
        workers=VALIDATION_WORKERS,
        sleep_between_candidates=SLEEP_BETWEEN_CANDIDATES,
    )

    return validator.run()


def run_stage_04(
    result_dir: Path,
    validated_candidates: Path,
) -> Path:
    print_header("STAGE 04 — RERANKING")

    output = result_dir / f"reranked_candidates_{BEAM_SIZE}.jsonl"

    if output.exists():
        print(f"[RANK] Reusing: {output}")
        return output

    validated_df = pd.read_json(validated_candidates, lines=True)

    ranker = PatchRanker()

    validated_dataset = Dataset.from_pandas(
        validated_df,
        preserve_index=False,
    )

    ranked_rows = ranker.rank(validated_dataset)
    ranked_dataset = Dataset.from_list(ranked_rows)

    ranker.save(ranked_dataset, output)

    print(f"[RANK] Candidates: {len(ranked_dataset)}")
    print(f"[RANK] Output: {output}")

    return output


def run_stage_05(
    benchmark,
    result_dir: Path,
    reranked_candidates: Path,
) -> list[Path]:
    print_header("STAGE 05 — RESULTS")

    reranked_df = pd.read_json(reranked_candidates, lines=True)

    results_generator = ResultsGenerator(
        output_dir=result_dir,
        beam_size=BEAM_SIZE,
    )

    final_results = results_generator.generate(
        reranked_df,
        benchmark=benchmark.name,
    )

    print(f"[RESULTS] Final patch files: {len(final_results)}")
    print(f"[RESULTS] Root: {result_dir}")

    return final_results


def run_benchmark(benchmark_name: str) -> None:
    benchmark = validate_benchmark_inputs(benchmark_name)
    result_dir = prepare_result_directory(benchmark)
    prepare_ensemble_metadata(benchmark, result_dir)

    print_header(f"T5APR — {benchmark.name}")
    print(f"[CONFIG] Benchmark:          {benchmark.name}")
    print(f"[CONFIG] Runnable benchmark: {benchmark.benchmark_root}")
    print(f"[CONFIG] Input assets:       {benchmark.generated_assets_root}")
    print(f"[CONFIG] New results:        {result_dir}")
    print(f"[CONFIG] Model:               {MODEL_NAME}")
    print(f"[CONFIG] Prefix:              {benchmark.prefix}")
    print(f"[CONFIG] Beam size:           {BEAM_SIZE}")
    print(f"[CONFIG] Checkpoints:         {NUM_CHECKPOINTS}")

    ensemble_output = run_stage_01(benchmark, result_dir)
    final_candidates = run_stage_02(
        benchmark,
        result_dir,
        ensemble_output,
    )
    validated_candidates = run_stage_03(
        benchmark,
        result_dir,
        final_candidates,
    )
    reranked_candidates = run_stage_04(
        result_dir,
        validated_candidates,
    )
    run_stage_05(
        benchmark,
        result_dir,
        reranked_candidates,
    )

    print_header(f"COMPLETED — {benchmark.name}")


def check_setup() -> None:
    """Check paths without running generation or validation."""
    print_header("T5APR SETUP CHECK")

    print(f"Project root:      {Path.cwd().resolve()}")
    print(f"Models root:       {CHECKPOINTS_ROOT}")
    print(f"Benchmarks root:   {next(iter(BENCHMARKS.values())).benchmark_root.parent}")
    print(f"Generated assets:  {GENERATED_ASSETS_ROOT}")
    print(f"Results root:      {RESULTS_ROOT}")

    print("\nGlobal:")
    print(f"  Checkpoints:     {'OK' if CHECKPOINTS_ROOT.exists() else 'MISSING'}")
    print(f"  Generated assets:{'OK' if GENERATED_ASSETS_ROOT.exists() else 'MISSING'}")

    print("\nBenchmarks:")
    for name, benchmark in BENCHMARKS.items():
        benchmark_ok = benchmark.benchmark_root.exists()
        assets_ok = benchmark.generated_assets_root.exists()
        print(
            f"  {name:<18} "
            f"benchmark={'OK' if benchmark_ok else 'MISSING':<7} "
            f"assets={'OK' if assets_ok else 'MISSING'}"
        )

    print("\nValidation registry:")
    for name in BENCHMARKS:
        status = "IMPLEMENTED" if name in VALIDATORS else "NOT IMPLEMENTED"
        print(f"  {name:<18} {status}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the cleaned T5APR pipeline."
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--benchmark",
        choices=list(BENCHMARKS),
        help="Run one configured benchmark.",
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Run every configured benchmark.",
    )

    group.add_argument(
        "--check",
        action="store_true",
        help="Check setup only.",
    )

    args = parser.parse_args()

    if args.check:
        check_setup()
        return

    validate_global_setup()

    if args.benchmark:
        run_benchmark(args.benchmark)
        return

    if args.all:
        for benchmark_name in BENCHMARKS:
            run_benchmark(benchmark_name)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
