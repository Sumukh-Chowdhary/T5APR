from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\kscho\OneDrive\Documents\T5APR")
BENCHMARKS_ROOT = Path(r"C:\Users\kscho\OneDrive\Documents\Benchmarks")
MODELS_ROOT = PROJECT_ROOT / "models"
CHECKPOINTS_ROOT = MODELS_ROOT / "checkpoints"
DATA_ROOT = PROJECT_ROOT / "data"
GENERATED_ASSETS_ROOT = PROJECT_ROOT / "generated_assets"
RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = PROJECT_ROOT / ".cache"

MODEL_NAME = "codet5-small-t5apr-multi"
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 256
MIN_TARGET_LENGTH = 0

BATCH_SIZE = 1
BEAM_SIZE = 100
NUM_RETURN_SEQUENCES = 100
NUM_CHECKPOINTS = 5

VALIDATION_TIMEOUT = 60
VALIDATION_WORKERS = 6
SLEEP_BETWEEN_CANDIDATES = 1.0

@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    benchmark_root_name: str
    metadata_file: str
    prefix: str

    @property
    def benchmark_root(self) -> Path:
        return BENCHMARKS_ROOT / self.benchmark_root_name

    @property
    def generated_assets_root(self) -> Path:
        return GENERATED_ASSETS_ROOT / self.name

    @property
    def results_root(self) -> Path:
        return RESULTS_ROOT / self.name

BENCHMARKS: dict[str, BenchmarkConfig] = {
    "QuixBugs-Python": BenchmarkConfig(
        name="QuixBugs-Python",
        benchmark_root_name="QuixBugs",
        metadata_file="QuixBugs_Python.jsonl",
        prefix="<python>",
    ),
    "QuixBugs-Java": BenchmarkConfig(
        name="QuixBugs-Java",
        benchmark_root_name="QuixBugs",
        metadata_file="QuixBugs_Java.jsonl",
        prefix="<java>",
    ),
    "Bears": BenchmarkConfig(
        name="Bears",
        benchmark_root_name="Bears",
        metadata_file="Bears.jsonl",
        prefix="<java>",
    ),
    "BugAID": BenchmarkConfig(
        name="BugAID",
        benchmark_root_name="BugAID",
        metadata_file="BugAid.jsonl",
        prefix="<javascript>",
    ),
    "Codeflaws": BenchmarkConfig(
        name="Codeflaws",
        benchmark_root_name="Codeflaws",
        metadata_file="Codeflaws.jsonl",
        prefix="<c>",
    ),
}

def get_benchmark(name: str) -> BenchmarkConfig:
    try:
        return BENCHMARKS[name]
    except KeyError as exc:
        available = ", ".join(BENCHMARKS)
        raise ValueError(
            f"Unknown benchmark: {name}. Available: {available}"
        ) from exc