"""
Ranking metrics (Recall@k, NDCG@k) and the positional-encoding ablation.

TODO (build spec steps 4-5):
    - Compute Recall@k and NDCG@k for a model's top-k predictions against the held-out target item.
    - Run both baseline and sequential transformer through the same evaluation.
    - Ablation: retrain the sequential model with use_positional_encoding=False, re-evaluate, and
      confirm the metric drop — this is what proves the improvement is genuinely coming from
      sequence position, not just extra model capacity.
"""

import math


def recall_at_k(predicted_topk: list[int], target_item: int) -> float:
    """Return 1.0 if target_item is in predicted_topk, else 0.0 (per-example; average across users)."""
    return 1.0 if target_item in predicted_topk else 0.0


def ndcg_at_k(predicted_topk: list[int], target_item: int) -> float:
    """Return the NDCG contribution for a single user (single relevant item, so IDCG is always 1)."""
    if target_item not in predicted_topk:
        return 0.0
    rank = predicted_topk.index(target_item) + 1  # 1-indexed
    return 1.0 / math.log2(rank + 1)


def evaluate_recall_and_ndcg(
    model, sequences: list, k: int = 10
) -> dict[str, float]:
    """Average Recall@k and NDCG@k across all held-out users.

    Raises NotImplementedError until a real model/prediction pipeline exists (build spec step 4).
    """
    raise NotImplementedError("Full evaluation loop not yet implemented — see build spec step 4.")


def run_positional_encoding_ablation(sequences: list) -> dict[str, dict[str, float]]:
    """Train with and without positional encoding, return both metric sets for comparison.

    Raises NotImplementedError until build spec step 5 is implemented.
    """
    raise NotImplementedError("Ablation harness not yet implemented — see build spec step 5.")
