"""Memory-mappable fp16 activation shard storage."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cotpressure.rollout.activations import CapturedActivation


@dataclass(frozen=True)
class ActivationIndexEntry:
    task_id: str
    offset: int
    length: int
    absolute_token_positions: tuple[int, ...]
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class ActivationShardSummary:
    data_path: Path
    index_path: Path
    shape: tuple[int, int, int]
    dtype: str
    entries: tuple[ActivationIndexEntry, ...]


def write_activation_shard(
    output_dir: Path,
    shard_index: int,
    captures: list[CapturedActivation],
    layer_indices: tuple[int, ...],
    token_stride: int,
) -> ActivationShardSummary:
    """Write a rollout batch as a flat, memory-mappable fp16 shard."""
    if not captures:
        raise ValueError("Cannot write an empty activation shard")
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = []
    entries = []
    offset = 0
    hidden_size: int | None = None
    for capture in captures:
        values = np.asarray(capture.values, dtype=np.float16)
        if values.ndim != 3:
            raise ValueError("Captured values must have shape [tokens, layers, hidden]")
        if values.shape[1] != len(layer_indices):
            raise ValueError("Captured layer dimension does not match layer indices")
        if values.shape[0] != len(capture.absolute_token_positions):
            raise ValueError("Captured token dimension does not match position metadata")
        if hidden_size is None:
            hidden_size = int(values.shape[2])
        elif values.shape[2] != hidden_size:
            raise ValueError("Hidden size changed within an activation shard")
        arrays.append(values)
        entries.append(
            ActivationIndexEntry(
                task_id=capture.task_id,
                offset=offset,
                length=int(values.shape[0]),
                absolute_token_positions=capture.absolute_token_positions,
                token_ids=capture.token_ids,
            )
        )
        offset += int(values.shape[0])
    combined = np.concatenate(arrays, axis=0)
    if combined.dtype != np.float16:
        raise AssertionError("Activation shard is not float16")

    stem = f"shard-{shard_index:05d}"
    data_path = output_dir / f"{stem}.npy"
    index_path = output_dir / f"{stem}.json"
    if data_path.exists() or index_path.exists():
        raise FileExistsError(f"Activation shard already exists: {stem}")
    data_temp = output_dir / f".{stem}.npy.tmp"
    index_temp = output_dir / f".{stem}.json.tmp"
    with data_temp.open("wb") as stream:
        np.save(stream, combined, allow_pickle=False)
    index_payload: dict[str, Any] = {
        "format_version": 1,
        "data_file": data_path.name,
        "dtype": str(combined.dtype),
        "shape": list(combined.shape),
        "layer_indices": list(layer_indices),
        "token_stride": token_stride,
        "entries": [asdict(entry) for entry in entries],
    }
    index_temp.write_text(
        json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(data_temp, data_path)
    os.replace(index_temp, index_path)
    return ActivationShardSummary(
        data_path=data_path,
        index_path=index_path,
        shape=(int(combined.shape[0]), int(combined.shape[1]), int(combined.shape[2])),
        dtype=str(combined.dtype),
        entries=tuple(entries),
    )


def open_activation_shard(index_path: Path) -> tuple[np.memmap, dict[str, Any]]:
    """Open a shard without loading its activation tensor into memory."""
    metadata = json.loads(index_path.read_text(encoding="utf-8"))
    data = np.load(index_path.parent / metadata["data_file"], mmap_mode="r")
    return data, metadata
