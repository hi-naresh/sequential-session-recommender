"""Ranking metrics ARE pure logic — test them for real; everything model-dependent stays stubbed."""

import pytest

from src.eval.ranking_metrics import recall_at_k, ndcg_at_k, evaluate_recall_and_ndcg, run_positional_encoding_ablation


def test_recall_at_k_hit():
    assert recall_at_k([3, 7, 2, 9], target_item=7) == 1.0


def test_recall_at_k_miss():
    assert recall_at_k([3, 7, 2, 9], target_item=42) == 0.0


def test_ndcg_at_k_hit_at_rank_1():
    # Rank 1 -> log2(2) = 1 -> NDCG contribution = 1.0
    assert ndcg_at_k([5], target_item=5) == 1.0


def test_ndcg_at_k_hit_at_rank_3():
    import math

    result = ndcg_at_k([1, 2, 5], target_item=5)
    assert abs(result - (1.0 / math.log2(4))) < 1e-9


def test_ndcg_at_k_miss():
    assert ndcg_at_k([1, 2, 3], target_item=99) == 0.0


def test_ndcg_at_k_higher_rank_scores_higher():
    """Sanity check: hitting at rank 1 should score higher than hitting at rank 5."""
    rank1 = ndcg_at_k([5], target_item=5)
    rank5 = ndcg_at_k([1, 2, 3, 4, 5], target_item=5)
    assert rank1 > rank5


def test_evaluate_recall_and_ndcg_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        evaluate_recall_and_ndcg(model=None, sequences=[])


def test_positional_ablation_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        run_positional_encoding_ablation(sequences=[])


# TODO once implemented, the key measured-claim assertion:
# def test_sequential_beats_baseline_and_ablation_confirms_position_matters():
#     ablation = run_positional_encoding_ablation(real_sequences)
#     assert ablation["with_position"]["recall@10"] > ablation["without_position"]["recall@10"]
