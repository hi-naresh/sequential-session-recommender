"""
Order-blind baseline: popularity or matrix-factorisation, no sequence awareness.

TODO (build spec step 2): implement as the honest floor to beat before building the sequential
transformer. A simple item-popularity ranking is the minimum viable version; matrix factorisation
(e.g. via implicit ALS) is a stronger optional upgrade if time allows.
"""

from src.data.sequences import UserSequence


class PopularityBaseline:
    """Ranks items by global interaction frequency, ignoring any per-user sequence order."""

    def fit(self, sequences: list[UserSequence]) -> "PopularityBaseline":
        raise NotImplementedError("Baseline fit not yet implemented — see build spec step 2.")

    def predict_topk(self, sequence: UserSequence, k: int = 10) -> list[int]:
        """Return the top-k most popular items, ignoring `sequence` entirely (order-blind)."""
        raise NotImplementedError("Baseline prediction not yet implemented — see build spec step 2.")
