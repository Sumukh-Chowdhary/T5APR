"""
T5APR - CoCoNuT Data Extraction and Preprocessing

Downloads/loads CoCoNuT datasets from Hugging Face, removes comments,
deduplicates examples, removes unchanged examples, and writes the
preprocessed data as JSONL.

This implementation is designed for the very large CoCoNuT datasets.
It intentionally avoids Hugging Face Dataset.map() intermediate caches
and Pandas conversion.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import pygments
from datasets import load_dataset
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, String

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
COCONUT_ROOT = DATA_ROOT / "CoCoNuT"
PREPROCESSED_ROOT = COCONUT_ROOT / "CoCoNuT_Preprocessed"
CACHE_ROOT = PROJECT_ROOT / ".cache"

COCONUT_DATASETS = {
    "python": {"repo": "h4iku/coconut_python2010", "lexer": "python", "output": "python2010.jsonl"},
    "c": {"repo": "h4iku/coconut_c2005", "lexer": "c", "output": "c2005.jsonl"},
    "javascript": {"repo": "h4iku/coconut_javascript2010", "lexer": "javascript", "output": "javascript2010.jsonl"},
    "java": {"repo": "h4iku/coconut_java2006", "lexer": "java", "output": "java2006.jsonl"},
}

class CoCoNutDataExtractor:
    """
    Extracts CoCoNuT training examples from the Hugging Face datasets.

    The extractor uses streaming so that the complete dataset does not
    need to be materialized in memory or stored as intermediate Arrow
    files.
    """
    def __init__(self, cache_directory: Path = CACHE_ROOT) -> None:
        self.cache_directory = cache_directory
        self.cache_directory.mkdir(parents=True, exist_ok=True)

    def load_dataset(self, repository: str):
        """
        Load a CoCoNuT dataset in streaming mode.
        """
        print(f"[EXTRACTOR] Loading: {repository}")
        dataset = load_dataset(repository, split="train", streaming=True, cache_dir=str(self.cache_directory))
        return dataset

class CoCoNutPreprocessor:
    """
    Performs the CoCoNuT preprocessing pipeline.

    Pipeline:
        raw examples
            ↓
        remove comments
            ↓
        whitespace-normalized deduplication key
            ↓
        remove duplicate examples
            ↓
        remove unchanged source/target
            ↓
        write JSONL
    """
    def __init__(self, batch_size: int = 1000) -> None:
        self.batch_size = batch_size

    @staticmethod
    def remove_comments(code: str, lexer) -> str:
        """
        Remove comments and documentation strings from code.
        """
        if not code:
            return ""
        try:
            lexed_code = pygments.lex(code, lexer)
            cleaned_code = []
            for token_type, token_value in lexed_code:
                if not (token_type in Comment or token_type in String.Doc):
                    cleaned_code.append(token_value)
            return "".join(cleaned_code).strip()
        except Exception:
            return code.strip()

    @staticmethod
    def normalize_for_deduplication(value: str) -> str:
        """
        Remove whitespace for duplicate comparison.

        This follows the original CoCoNuT preprocessing behavior.
        """
        return "".join(value.split())

    @staticmethod
    def make_deduplication_key(source: str, target: str, context: str) -> bytes:
        """
        Create a compact SHA-256 key for:

            source + target + context

        Using a hash instead of storing the complete strings in the
        Python set keeps memory usage considerably lower.
        """
        normalized_source = CoCoNutPreprocessor.normalize_for_deduplication(source)
        normalized_target = CoCoNutPreprocessor.normalize_for_deduplication(target)
        normalized_context = CoCoNutPreprocessor.normalize_for_deduplication(context)
        combined = normalized_source + "\x00" + normalized_target + "\x00" + normalized_context
        return hashlib.sha256(combined.encode("utf-8", errors="replace")).digest()

    @staticmethod
    def is_valid_example(source: str, target: str) -> bool:
        """
        Remove examples where source and target are identical.

        Empty targets are also discarded.
        """
        if not target.strip():
            return False
        normalized_source = CoCoNutPreprocessor.normalize_for_deduplication(source)
        normalized_target = CoCoNutPreprocessor.normalize_for_deduplication(target)
        if normalized_source == normalized_target:
            return False
        return True

    def process(self, dataset, lexer_name: str, output_file: Path) -> dict[str, int]:
        """
        Stream, preprocess, deduplicate, and write the dataset.

        No intermediate Hugging Face Arrow dataset is created.
        """
        output_file.parent.mkdir(parents=True, exist_ok=True)
        lexer = get_lexer_by_name(lexer_name)
        seen: set[bytes] = set()
        total = 0
        comment_processed = 0
        duplicates = 0
        unchanged = 0
        written = 0
        print(f"[PREPROCESSOR] Output: {output_file}")
        with output_file.open("w", encoding="utf-8") as output:
            for example in dataset:
                total += 1
                source = example.get("rem", "") or ""
                target = example.get("add", "") or ""
                context = example.get("context", "") or ""
                source = self.remove_comments(source, lexer)
                target = self.remove_comments(target, lexer)
                comment_processed += 1
                if not self.is_valid_example(source, target):
                    unchanged += 1
                    continue
                key = self.make_deduplication_key(source, target, context)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                processed_example: dict[str, Any] = {"rem": source, "add": target, "context": context}
                if "meta" in example:
                    processed_example["meta"] = example["meta"]
                output.write(json.dumps(processed_example, ensure_ascii=False) + "\n")
                written += 1
                if total % 100_000 == 0:
                    print(f"[PREPROCESSOR] Processed: {total:,} | Written: {written:,} | Duplicates: {duplicates:,} | Unchanged: {unchanged:,}")
        return {"total": total, "comment_processed": comment_processed, "duplicates": duplicates, "unchanged": unchanged, "written": written}

def process_language(language: str, configuration: dict[str, str], extractor: CoCoNutDataExtractor, preprocessor: CoCoNutPreprocessor) -> None:
    print()
    print("=" * 70)
    print(f"PROCESSING {language.upper()}")
    print("=" * 70)
    repository = configuration["repo"]
    lexer_name = configuration["lexer"]
    output_name = configuration["output"]
    dataset = extractor.load_dataset(repository)
    print("[EXTRACTOR] Streaming dataset loaded")
    output_file = PREPROCESSED_ROOT / output_name
    statistics = preprocessor.process(dataset=dataset, lexer_name=lexer_name, output_file=output_file)
    print()
    print(f"[RESULT] {language.upper()}")
    print(f"  Input examples:      {statistics['total']:,}")
    print(f"  Comment processed:   {statistics['comment_processed']:,}")
    print(f"  Duplicates removed:  {statistics['duplicates']:,}")
    print(f"  Unchanged removed:   {statistics['unchanged']:,}")
    print(f"  Final examples:      {statistics['written']:,}")
    print(f"  Output: {output_file}")

def main() -> None:
    print()
    print("=" * 70)
    print("T5APR CoCoNuT PREPROCESSING")
    print("=" * 70)
    print(f"Project root:       {PROJECT_ROOT}")
    print(f"CoCoNuT data:       {COCONUT_ROOT}")
    print(f"Preprocessed data:  {PREPROCESSED_ROOT}")
    print()
    PREPROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    extractor = CoCoNutDataExtractor()
    preprocessor = CoCoNutPreprocessor(batch_size=1000)
    for language, configuration in COCONUT_DATASETS.items():
        process_language(language=language, configuration=configuration, extractor=extractor, preprocessor=preprocessor)
    print()
    print("=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"Output directory: {PREPROCESSED_ROOT}")

if __name__ == "__main__":
    main()