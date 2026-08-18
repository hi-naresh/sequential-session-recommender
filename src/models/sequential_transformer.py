"""
Sequential transformer recommender: multi-head self-attention over interaction sequences.

TODO (build spec step 3):
    - Item embedding layer + learned positional embeddings (so recency is explicit, not implied).
    - Multi-head self-attention encoder with causal masking (only attend to past interactions).
    - Next-item prediction head (cross-entropy over the item vocabulary, or sampled softmax if the
      catalogue is large).
    - `use_positional_encoding` flag to support the step-5 ablation (disable/randomise positional
      embeddings and confirm the metric drop).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from src.data.sequences import UserSequence, MAX_SEQ_LEN


@dataclass
class ModelConfig:
    num_items: int
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    max_seq_len: int = MAX_SEQ_LEN
    use_positional_encoding: bool = True  # flip to False for the step-5 ablation


class SequentialTransformerRecommender(nn.Module):
    """Skeleton module — layers declared, forward pass not yet implemented."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.item_embedding = nn.Embedding(config.num_items, config.embed_dim)
        self.position_embedding = (
            nn.Embedding(config.max_seq_len, config.embed_dim)
            if config.use_positional_encoding
            else None
        )
        # TODO: causal-masked TransformerEncoder (nn.TransformerEncoder with a causal mask, or a
        # custom multi-head attention stack), plus a next-item prediction head
        # (nn.Linear(embed_dim, num_items)).
        self.encoder = None  # TODO
        self.output_head = None  # TODO

    def forward(self, item_sequence: torch.Tensor) -> torch.Tensor:
        """Return logits over the item vocabulary for the next-item prediction.

        Raises NotImplementedError until build spec step 3 is implemented.
        """
        raise NotImplementedError("Forward pass not yet implemented — see build spec step 3.")


def train_sequential_model(
    sequences: list[UserSequence], config: ModelConfig
) -> SequentialTransformerRecommender:
    """Train the model with a next-item prediction loss.

    Raises NotImplementedError until build spec step 3 is implemented.
    """
    raise NotImplementedError("Training loop not yet implemented — see build spec step 3.")
