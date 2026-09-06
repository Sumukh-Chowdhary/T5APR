"""
T5APR Complete Patch Generation Pipeline

Pipeline:

    Checkpoint Ensemble
            ↓
      Patch Generation
            ↓
        Ranking
            ↓
        Results

Supports all T5APR benchmarks:

    - QuixBugs-Java
    - QuixBugs-Python
    - Defects4J
    - BugAID
    - Codeflaws
    - ManyBugs
    - Bears
"""

from pathlib import Path
import argparse
import pandas as pd
from datasets import Dataset

from checkpoint_ensemble import CheckpointEnsemble
from patch_generator import PatchGenerator
from rank import PatchRanker
from results import ResultsGenerator

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
BENCHMARKS_DIR = PROJECT_ROOT / "generated_assets"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 256
BATCH_SIZE = 1  # num_beams=100 already means 100 (or 200 at batch_size=2) sequences tracked per generate() call
BEAM_SIZE = 100
NUM_RETURN_SEQUENCES = 100
NUM_CHECKPOINTS = 5

BENCHMARK_CONFIG = {
    "QuixBugs-Java": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "QuixBugs_Java.jsonl",
        "prefix": "<java>",
    },
    "QuixBugs-Python": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "QuixBugs_Python.jsonl",
        "prefix": "<python>",
    },
    "Defects4J": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "Defects4J.jsonl",
        "prefix": "<java>",
    },
    "BugAID": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "BugAid.jsonl",
        "prefix": "<javascript>",
    },
    "Codeflaws": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "Codeflaws.jsonl",
        "prefix": "<c>",
    },
    "ManyBugs": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "ManyBugs.jsonl",
        "prefix": "<c>",
    },
    "Bears": {
        "model_name": "codet5-small-t5apr-multi",
        "metadata": "Bears.jsonl",
        "prefix": "<java>",
    },
}

def run_benchmark(benchmark: str):
    if benchmark not in BENCHMARK_CONFIG:
        raise ValueError(
            f"Unknown benchmark: {benchmark}\n\n"
            f"Available benchmarks:\n"
            + "\n".join(BENCHMARK_CONFIG.keys())
        )

    config = BENCHMARK_CONFIG[benchmark]
    model_name = config["model_name"]
    metadata_file = config["metadata"]
    prefix = config["prefix"]

    benchmark_dir = BENCHMARKS_DIR / benchmark
    output_dir = OUTPUT_ROOT / benchmark

    print("\n")
    print("=" * 70)
    print(f"STARTING BENCHMARK: {benchmark}")
    print("=" * 70)
    print(f"[CONFIG] Benchmark:             {benchmark}")
    print(f"[CONFIG] Benchmark directory:   {benchmark_dir}")
    print(f"[CONFIG] Checkpoints directory: {CHECKPOINTS_DIR}")
    print(f"[CONFIG] Output directory:      {output_dir}")
    print(f"[CONFIG] Model:                 {model_name}")
    print(f"[CONFIG] Prefix:                {prefix}")

    if not benchmark_dir.exists():
        raise FileNotFoundError(f"Benchmark directory not found:\n{benchmark_dir}")

    if not CHECKPOINTS_DIR.exists():
        raise FileNotFoundError(f"Checkpoint directory not found:\n{CHECKPOINTS_DIR}")

    required_files = ["rem.txt", "context.txt", metadata_file]
    for filename in required_files:
        file_path = benchmark_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required benchmark file not found:\n{file_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_target = output_dir / metadata_file
    if not metadata_target.exists():
        metadata_target.write_bytes((benchmark_dir / metadata_file).read_bytes())

    print("\n" + "=" * 70)
    print("[PIPELINE] STAGE 1: CHECKPOINT ENSEMBLE")
    print("=" * 70)

    ensemble_output = output_dir / f"sequences_{BEAM_SIZE}.jsonl"
    if ensemble_output.exists():
        print("[PIPELINE] Existing ensemble output found.")
        print(f"[PIPELINE] Reusing: {ensemble_output}")
    else:
        ensemble = CheckpointEnsemble(
            checkpoints_dir=CHECKPOINTS_DIR,
            output_dir=output_dir,
            model_name=model_name,
            prefix=prefix,
            bugs_metadata_file=metadata_file,
            max_input_length=MAX_INPUT_LENGTH,
            max_target_length=MAX_TARGET_LENGTH,
            beam_size=BEAM_SIZE,
            num_return_sequences=NUM_RETURN_SEQUENCES,
            batch_size=BATCH_SIZE,
            num_checkpoints=NUM_CHECKPOINTS,
        )
        ensemble_output = ensemble.run(input_dir=benchmark_dir)

    print(f"\n[PIPELINE] Ensemble output ready:\n{ensemble_output}")

    print("\n" + "=" * 70)
    print("[PIPELINE] STAGE 2: PATCH GENERATION")
    print("=" * 70)

    rem_path = benchmark_dir / "rem.txt"
    sources = [line.strip() for line in rem_path.read_text(encoding="utf-8").splitlines()]

    add_path = benchmark_dir / "add.txt"
    if add_path.exists():
        targets = [line.strip() for line in add_path.read_text(encoding="utf-8").splitlines()]
    else:
        targets = [""] * len(sources)

    ensemble_df = pd.read_json(ensemble_output, lines=True)

    patch_generator = PatchGenerator(output_size=NUM_RETURN_SEQUENCES, num_checkpoints=NUM_CHECKPOINTS)
    generated_patches = patch_generator.process(ensemble_df, sources=sources, targets=targets)

    print("\n[PIPELINE] Patch generation complete.")
    print(f"[PIPELINE] Candidates generated: {len(generated_patches)}")

    print("\n" + "=" * 70)
    print("[PIPELINE] STAGE 3: PATCH RANKING")
    print("=" * 70)

    ranker = PatchRanker()
    candidate_dataset = Dataset.from_pandas(generated_patches, preserve_index=False)
    ranked_results = ranker.rank(candidate_dataset)

    if isinstance(ranked_results, Dataset):
        ranked_df = ranked_results.to_pandas()
    else:
        ranked_df = pd.DataFrame(ranked_results)

    metadata_columns = ["bugid", "decoded_sequences", "source", "target", "exact_match", "correct"]
    metadata_lookup = generated_patches.drop_duplicates(subset=["bugid", "decoded_sequences"])[metadata_columns]

    ranked_patches = ranked_df.merge(metadata_lookup, on=["bugid", "decoded_sequences"], how="left")

    print("\n[PIPELINE] Ranking complete.")
    print(f"[PIPELINE] Ranked patches: {len(ranked_patches)}")

    print("\n" + "=" * 70)
    print("[PIPELINE] STAGE 4: RESULTS")
    print("=" * 70)

    results_generator = ResultsGenerator(output_dir=output_dir, beam_size=BEAM_SIZE)
    final_results = results_generator.generate(ranked_patches, benchmark=benchmark)

    print(f"\n[PIPELINE] Final results generated: {len(final_results)}")
    print("\n" + "=" * 70)
    print(f"BENCHMARK COMPLETE: {benchmark}")
    print("=" * 70)

def run_all():
    print("\n")
    print("=" * 70)
    print("T5APR — RUNNING ALL BENCHMARKS")
    print("=" * 70)

    benchmarks = list(BENCHMARK_CONFIG.keys())
    print("\nBenchmarks:")
    for benchmark in benchmarks:
        print(f"  - {benchmark}")

    print("\n")
    for benchmark in benchmarks:
        try:
            run_benchmark(benchmark)
        except Exception as error:
            print("\n")
            print("=" * 70)
            print(f"BENCHMARK FAILED: {benchmark}")
            print("=" * 70)
            print(f"\nERROR:\n{error}")
            print("\n[PIPELINE] Continuing with the next benchmark...")

    print("\n")
    print("=" * 70)
    print("ALL BENCHMARKS FINISHED")
    print("=" * 70)

def main():
    parser = argparse.ArgumentParser(description="T5APR patch generation pipeline")
    parser.add_argument("--benchmark", type=str, choices=list(BENCHMARK_CONFIG.keys()), help="Run one specific benchmark")
    parser.add_argument("--all", action="store_true", help="Run all configured benchmarks")

    args = parser.parse_args()

    if args.all:
        run_all()
    elif args.benchmark:
        run_benchmark(args.benchmark)
    else:
        parser.print_help()
        print("\nExample:")
        print("  python pipeline.py --benchmark QuixBugs-Java")
        print("  python pipeline.py --all")

if __name__ == "__main__":
    main()