"""
T5APR - Results Generator

Final stage of the T5APR pipeline.

Takes the final ranked/validated patch candidates and
stores them in a structured format for later evaluation.
"""

import json
from pathlib import Path
import pandas as pd

class ResultsGenerator:
    """
    Generates final T5APR patch results.

    Responsibilities:
        - Group patches by bug
        - Select plausible/correct patches
        - Identify multi-hunk patches
        - Save each patch as a separate JSON file
        - Preserve validation and ranking information
    """
    def __init__(self, output_dir: str | Path, beam_size: int = 100):
        self.output_dir = Path(output_dir)
        self.beam_size = beam_size

    @staticmethod
    def get_plausibles(dataframe: pd.DataFrame, benchmark: str | None = None) -> pd.DataFrame:
        """
        Select patches that passed validation.

        For ManyBugs and BugAID, the author's implementation
        uses the 'correct' field.

        For other benchmarks, the 'plausible' field is used.
        """
        if benchmark in {"ManyBugs", "BugAID"}:
            if "correct" in dataframe.columns:
                return dataframe.loc[dataframe["correct"] == True]

        if "plausible" in dataframe.columns:
            return dataframe.loc[dataframe["plausible"] == True]

        # If validation information is not available,
        # retain the ranked candidates.
        return dataframe

    @staticmethod
    def is_multi_hunk(bugid: str, hunk, not_hunks_bugids: set[str] | None = None) -> bool:
        """
        Determines whether a patch belongs to a multi-hunk bug.

        The author's implementation identifies a multi-hunk
        bug using hunk == 1 together with a list of known
        single-hunk exceptions.
        """
        if not_hunks_bugids:
            return hunk == 1 and bugid not in not_hunks_bugids
        return False

    def save_patch(self, patch, benchmark: str, bugid: str, patch_index: int, multi_hunk: bool) -> Path:
        """
        Saves one final patch as a JSON file.
        """
        # main.py passes a benchmark-specific results directory already:
        # results/<benchmark>. Do not append <benchmark> again.
        save_dir = self.output_dir / f"plausible_patches_{self.beam_size}" / str(bugid)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = save_dir / f"{str(patch_index).zfill(3)}.json"

        result = {
            "exact_match": self._get_value(patch, "exact_match"),
            "correct": self._get_value(patch, "correct"),
            "plausible": self._get_value(patch, "plausible"),
            "multi-hunk": multi_hunk,
            "source": self._get_value(patch, "source"),
            "patch": self._get_value(patch, "decoded_sequences"),
            "target": self._get_value(patch, "target"),
        }

        with open(output_path, "w", encoding="utf-8") as patch_file:
            json.dump(result, patch_file, indent=4)

        return output_path

    @staticmethod
    def _get_value(patch, field: str):
        """
        Safely retrieves a field from either a pandas
        row or a dictionary.
        """
        if isinstance(patch, dict):
            return patch.get(field)
        return getattr(patch, field, None)

    def generate(self, ranked_patches, benchmark: str = "T5APR", not_hunks_bugids: set[str] | None = None):
        """
        Generate final result files.

        Parameters
        ----------
        ranked_patches:
            Final ranked/validated candidates.

        benchmark:
            Benchmark name used for organizing output.

        not_hunks_bugids:
            Known single-hunk exceptions.

        Returns
        -------
        list[Path]
            Paths of generated result files.
        """
        if isinstance(ranked_patches, pd.DataFrame):
            dataframe = ranked_patches.copy()
        elif hasattr(ranked_patches, "to_pandas"):
            dataframe = ranked_patches.to_pandas()
        elif isinstance(ranked_patches, list):
            dataframe = pd.DataFrame(ranked_patches)
        else:
            raise TypeError("ranked_patches must be a DataFrame, Dataset, or list.")

        if dataframe.empty:
            print("[RESULTS] No patches to save.")
            return []

        dataframe = self.get_plausibles(dataframe, benchmark)

        if dataframe.empty:
            print("[RESULTS] No plausible patches found.")
            return []

        generated_files = []

        for bugid, bug_patches in dataframe.groupby("bugid"):
            bug_patches = bug_patches.reset_index(drop=True)
            
            for patch_index, patch in enumerate(bug_patches.itertuples(name="Patch")):
                hunk = getattr(patch, "hunk", None)
                multi_hunk = self.is_multi_hunk(str(bugid), hunk, not_hunks_bugids)
                
                output_path = self.save_patch(
                    patch=patch,
                    benchmark=benchmark,
                    bugid=str(bugid),
                    patch_index=patch_index,
                    multi_hunk=multi_hunk,
                )
                generated_files.append(output_path)

        print(f"[RESULTS] Generated {len(generated_files)} final patches.")
        return generated_files