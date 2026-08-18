"""
Build per-user chronological interaction sequences and a leave-last-interaction-out split.

TODO (build spec step 1):
    - Load a public timestamped user-item interaction dataset (e.g. MovieLens with timestamps).
    - Group by user, sort by timestamp, truncate to the most recent MAX_SEQ_LEN interactions.
    - For each user, hold out the final interaction as the evaluation target; everything before it
      is the input sequence (leave-last-interaction-out, avoids leakage).
"""

from dataclasses import dataclass

MAX_SEQ_LEN = 50  # bounded sequence length per build spec scope


@dataclass
class UserSequence:
    user_id: str
    item_sequence: list[int]  # chronologically ordered item ids, input to the model
    target_item: int  # the held-out final interaction to predict


def build_user_sequences(interactions_path: str, max_seq_len: int = MAX_SEQ_LEN) -> list[UserSequence]:
    """Load interactions and build per-user sequences with leave-last-out targets.

    Raises NotImplementedError until build spec step 1 is implemented.
    """
    raise NotImplementedError("Sequence construction not yet implemented — see build spec step 1.")
