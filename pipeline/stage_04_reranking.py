from collections import defaultdict
from pathlib import Path
from datasets import Dataset

class PatchRanker:
    """
    Consolidates and ranks candidate patches produced by the
    checkpoint ensemble.

    Responsibilities:
        1. Normalize whitespace
        2. Rank candidates using checkpoint rank
        3. Break ties using sequence likelihood score
        4. Remove unchanged patches
        5. Deduplicate patches
        6. Add an empty patch when necessary
        7. Handle multi-hunk bugs
    """
    def __init__(self, buggy_source: dict | None = None):
        """
        Parameters
        ----------
        buggy_source:
            Optional mapping:

                {
                    "bug_id": buggy_source_code
                }

            Used to remove generated patches that are
            identical to the original buggy source.
        """
        self.buggy_source = buggy_source if buggy_source is not None else {}

    @staticmethod
    def normalize_whitespace(patch: str) -> str:
        """
        Normalizes whitespace characters in a generated
        patch.

        This ensures patches differing only in whitespace
        are treated as equivalent.
        """
        return " ".join(patch.split())

    @staticmethod
    def checkpoint_rank(checkpoint: str) -> int:
        """
        Extracts the training step from a checkpoint name.

        Example:

            checkpoint-1000 -> 1000
        """
        try:
            return int(checkpoint.split("-")[-1])
        except (ValueError, IndexError):
            return 0

    def remove_unchanged_patch(self, bug_id: str, patch: str) -> bool:
        """
        Returns True if the generated patch is different
        from the original buggy source.

        If buggy source information is unavailable, the
        candidate is retained.
        """
        if bug_id not in self.buggy_source:
            return True

        buggy = self.normalize_whitespace(self.buggy_source[bug_id])
        generated = self.normalize_whitespace(patch)
        return buggy != generated

    @staticmethod
    def sequence_score(value) -> float:
        """
        Return a numeric sequence score.

        JSON serialization can turn -inf into null. T5APR uses -inf
        for manually added empty patches, so null must be interpreted
        as -inf rather than causing ranking to fail.
        """
        if value is None:
            return float("-inf")
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("-inf")

    def sort_candidates(self, candidates: list[dict]) -> list[dict]:
        """
        Sort candidates according to:

            1. checkpoint rank
            2. sequence score

        Earlier checkpoint rank has priority.

        Within the same checkpoint, candidates with the
        better sequence likelihood are ranked first.
        """
        return sorted(
            candidates,
            key=lambda candidate: (
                self.checkpoint_rank(candidate["checkpoint"]),
                -self.sequence_score(candidate["sequences_scores"]),
            ),
        )

    def deduplicate(self, candidates: list[dict]) -> list[dict]:
        """
        Removes duplicate normalized patches.

        The first occurrence is retained, meaning that
        checkpoint rank and sequence score determine which
        duplicate survives.
        """
        seen = set()
        unique = []

        for candidate in candidates:
            normalized = self.normalize_whitespace(candidate["decoded_sequences"])
            if normalized in seen:
                continue
            seen.add(normalized)
            candidate = dict(candidate)
            candidate["decoded_sequences"] = normalized
            unique.append(candidate)

        return unique

    @staticmethod
    def add_empty_patch(candidates: list[dict]) -> list[dict]:
        """
        Adds an empty patch at the beginning when no empty
        patch is already present.

        This accounts for deletion-operator patches.
        """
        has_empty_patch = any(candidate["decoded_sequences"].strip() == "" for candidate in candidates)

        if not has_empty_patch:
            empty_patch = {
                "checkpoint": "empty",
                "decoded_sequences": "",
                "sequences_scores": 0.0,
            }
            candidates.insert(0, empty_patch)

        return candidates

    def rank_single_hunk(self, candidates: list[dict]) -> list[dict]:
        """
        Performs the complete ranking process for one hunk.
        """
        for candidate in candidates:
            candidate["decoded_sequences"] = self.normalize_whitespace(candidate["decoded_sequences"])

        candidates = self.sort_candidates(candidates)
        candidates = self.deduplicate(candidates)
        candidates = self.add_empty_patch(candidates)
        return candidates

    def rank_multi_hunk(self, hunk_candidates: dict[int, list[dict]]) -> list[dict]:
        """
        Handles multi-hunk bugs.

        Only patches that occur across all hunks are retained.

        The resulting patches are sorted using the maximum
        sequence score observed for the patch.
        """
        if not hunk_candidates:
            return []

        # Normalize patches independently for each hunk
        normalized_by_hunk = {}
        for hunk_id, candidates in hunk_candidates.items():
            normalized_by_hunk[hunk_id] = self.rank_single_hunk(candidates)

        # Build patch -> candidates mapping
        patch_maps = []
        for candidates in normalized_by_hunk.values():
            patch_map = {}
            for candidate in candidates:
                patch = candidate["decoded_sequences"]
                if patch not in patch_map:
                    patch_map[patch] = candidate
            patch_maps.append(patch_map)

        # Keep only patches present in every hunk
        common_patches = set(patch_maps[0].keys())
        for patch_map in patch_maps[1:]:
            common_patches.intersection_update(patch_map.keys())

        # Construct combined candidates
        combined = []
        for patch in common_patches:
            candidates_for_patch = [patch_map[patch] for patch_map in patch_maps]
            max_score = max(self.sequence_score(candidate["sequences_scores"]) for candidate in candidates_for_patch)
            
            selected = dict(candidates_for_patch[0])
            selected["sequences_scores"] = max_score
            combined.append(selected)

        # Sort by sequence score
        combined.sort(key=lambda candidate: -self.sequence_score(candidate["sequences_scores"]))
        return combined

    def group_candidates(self, dataset: Dataset) -> dict:
        """
        Groups ensemble candidates by:

            bugid -> hunk -> candidates
        """
        grouped = defaultdict(lambda: defaultdict(list))

        '''for example in dataset:
            grouped[example["bugid"]][int(example["hunk"])].append({
                "checkpoint": example["checkpoint"],
                "decoded_sequences": example["decoded_sequences"],
                "sequences_scores": example["sequences_scores"],
            })'''

        for example in dataset:
            candidate = dict(example)
            candidate.pop("bugid", None)
            candidate.pop("hunk", None)

            grouped[example["bugid"]][int(example["hunk"])].append(candidate)

        return grouped

    def rank(self, dataset: Dataset) -> Dataset:
        """
        Runs ranking and consolidation for all bugs.

        Single-hunk bugs are ranked independently.

        Multi-hunk bugs retain only patches shared by all
        hunks.
        """
        # JSONL produced by the candidate-processing stage may contain
        # null for candidates whose original score was -inf.
        # Normalize those values before grouping/ranking.
        normalized_dataset = []
        for example in dataset:
            example = dict(example)
            example["sequences_scores"] = self.sequence_score(
                example.get("sequences_scores")
            )
            normalized_dataset.append(example)

        grouped = self.group_candidates(normalized_dataset)
        final_results = []

        for bug_id, hunks in grouped.items():
            if len(hunks) == 1:
                hunk_id = next(iter(hunks))
                ranked = self.rank_single_hunk(hunks[hunk_id])
                
                for rank, candidate in enumerate(ranked):
                    final_results.append({
                        "bugid": bug_id,
                        "hunk": hunk_id,
                        "rank": rank,
                        **candidate,
                    })
            else:
                ranked = self.rank_multi_hunk(hunks)
                
                for rank, candidate in enumerate(ranked):
                    final_results.append({
                        "bugid": bug_id,
                        "hunk": "multi",
                        "rank": rank,
                        **candidate,
                    })

        return final_results

    def save(self, dataset: Dataset, output_path: Path):
        """
        Saves ranked candidates as JSONL.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_json(output_path)
        print(f"[RANK] Saved: {output_path}")