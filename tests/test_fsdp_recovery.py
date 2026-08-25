"""Tests for deterministic recovery of sharded FSDP tensor values."""

from __future__ import annotations

import pytest
import torch

from cotpressure.rl.fsdp_recovery import merge_local_shards


def test_merge_local_shards_concatenates_rank_order() -> None:
    first = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    second = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    merged = merge_local_shards((first, second), (4, 2), 0)
    assert torch.equal(
        merged,
        torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        ),
    )


def test_merge_local_shards_removes_padding() -> None:
    first = torch.tensor([[1], [2]])
    second = torch.tensor([[3], [99]])
    merged = merge_local_shards((first, second), (3, 1), 0)
    assert torch.equal(merged, torch.tensor([[1], [2], [3]]))


def test_merge_local_shards_rejects_incompatible_shapes() -> None:
    with pytest.raises(ValueError, match="unsharded dimension"):
        merge_local_shards(
            (torch.zeros(2, 2), torch.zeros(2, 3)),
            (4, 2),
            0,
        )
