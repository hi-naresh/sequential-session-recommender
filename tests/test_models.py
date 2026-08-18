"""Stub tests for the baseline and sequential transformer models."""

import pytest

from src.models.baseline import PopularityBaseline
from src.models.sequential_transformer import SequentialTransformerRecommender, ModelConfig


def test_baseline_fit_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        PopularityBaseline().fit([])


def test_baseline_predict_not_yet_implemented():
    baseline = PopularityBaseline()
    with pytest.raises(NotImplementedError):
        baseline.predict_topk(sequence=None, k=10)


def test_model_config_defaults():
    config = ModelConfig(num_items=1000)
    assert config.use_positional_encoding is True
    assert config.embed_dim == 128


def test_model_config_ablation_flag():
    config = ModelConfig(num_items=1000, use_positional_encoding=False)
    assert config.use_positional_encoding is False


def test_model_forward_not_yet_implemented():
    model = SequentialTransformerRecommender(ModelConfig(num_items=100))
    import torch

    with pytest.raises(NotImplementedError):
        model.forward(torch.zeros(1, 10, dtype=torch.long))
