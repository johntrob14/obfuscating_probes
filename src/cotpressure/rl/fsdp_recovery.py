"""Recover a Hugging Face state dictionary from trusted verl FSDP shards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


def merge_local_shards(
    local_shards: Sequence[Tensor],
    global_shape: Sequence[int],
    shard_dimension: int,
) -> Tensor:
    """Concatenate ordered local shards and remove any FSDP padding."""
    if not local_shards:
        raise ValueError("At least one local shard is required")
    if shard_dimension < 0 or shard_dimension >= len(global_shape):
        raise ValueError("Shard dimension is outside the global tensor rank")
    reference_shape = list(local_shards[0].shape)
    for shard in local_shards:
        if shard.ndim != len(global_shape):
            raise ValueError("Local shard rank does not match global tensor rank")
        for dimension, size in enumerate(shard.shape):
            if dimension != shard_dimension and size != reference_shape[dimension]:
                raise ValueError("Local shards disagree on an unsharded dimension")
    merged = torch.cat(tuple(local_shards), dim=shard_dimension)
    expected_shape = tuple(int(size) for size in global_shape)
    for dimension, size in enumerate(expected_shape):
        if dimension == shard_dimension:
            if merged.shape[dimension] < size:
                raise ValueError("Merged shard dimension is smaller than the global size")
        elif merged.shape[dimension] != size:
            raise ValueError("Merged tensor disagrees with the global shape")
    if tuple(merged.shape) != expected_shape:
        merged = merged.narrow(shard_dimension, 0, expected_shape[shard_dimension])
    if tuple(merged.shape) != expected_shape:
        raise ValueError("Merged tensor does not match the global shape")
    return merged


def load_and_merge_dtensor_shards(paths: Sequence[Path]) -> dict[str, Tensor]:
    """Load trusted rank-ordered DTensor state dictionaries and merge them."""
    if not paths:
        raise ValueError("At least one model shard path is required")
    state_dicts = [_load_trusted_state_dict(path) for path in paths]
    expected_keys = tuple(state_dicts[0])
    for state_dict in state_dicts[1:]:
        if tuple(state_dict) != expected_keys:
            raise ValueError("Model shard state dictionaries have different keys")

    merged: dict[str, Tensor] = {}
    for key in expected_keys:
        values = [state_dict[key] for state_dict in state_dicts]
        first = values[0]
        placements = tuple(first.placements)
        if len(placements) != 1:
            raise ValueError(f"{key} does not have exactly one DTensor placement")
        shard_dimension = getattr(placements[0], "dim", None)
        if not isinstance(shard_dimension, int):
            raise ValueError(f"{key} is not represented by a shard placement")
        global_shape = tuple(int(size) for size in first.shape)
        for value in values[1:]:
            if tuple(int(size) for size in value.shape) != global_shape:
                raise ValueError(f"{key} has inconsistent global shapes")
            if tuple(str(item) for item in value.placements) != tuple(
                str(item) for item in placements
            ):
                raise ValueError(f"{key} has inconsistent placements")
        local_shards = [value.to_local() for value in values]
        merged[key] = merge_local_shards(
            local_shards,
            global_shape,
            shard_dimension,
        )
    return merged


def _load_trusted_state_dict(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(
        path,
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected a state-dictionary mapping in {path}")
    return payload
