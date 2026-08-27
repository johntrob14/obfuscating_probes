"""Typed configuration for deterministic parallel activation capture."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class ParallelCaptureRunConfig:
    phase: str
    base_config: str
    base_config_byte_count: int
    base_config_sha256: str
    rollout_file: str
    rollout_byte_count: int
    rollout_sha256: str
    main_directory: str
    initial_shard_count: int
    total_record_count: int
    shard_rollout_count: int
    merge_result: str


@dataclass(frozen=True)
class ParallelCaptureWorkerConfig:
    worker_id: str
    record_start: int
    record_end: int
    output_directory: str


@dataclass(frozen=True)
class ParallelCaptureConfig:
    run: ParallelCaptureRunConfig
    workers: tuple[ParallelCaptureWorkerConfig, ...]


def load_parallel_capture_config(path: Path) -> ParallelCaptureConfig:
    """Load and validate a parallel activation capture configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"run", "workers"}:
        raise ValueError("Parallel capture config must contain run and workers")
    config = ParallelCaptureConfig(
        run=_build_dataclass(
            ParallelCaptureRunConfig, cast(dict[str, Any], raw["run"])
        ),
        workers=tuple(
            _build_dataclass(ParallelCaptureWorkerConfig, item)
            for item in cast(list[dict[str, Any]], raw["workers"])
        ),
    )
    _validate_parallel_capture_config(config)
    return config


def _validate_parallel_capture_config(config: ParallelCaptureConfig) -> None:
    run = config.run
    if run.phase != "causal_probe_parallel_capture":
        raise ValueError("Parallel capture phase changed")
    positive = (
        run.base_config_byte_count,
        run.rollout_byte_count,
        run.total_record_count,
        run.shard_rollout_count,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("Parallel capture counts and byte sizes must be positive")
    if run.initial_shard_count < 0:
        raise ValueError("Parallel capture initial shard count cannot be negative")
    for name, digest in (
        ("base_config_sha256", run.base_config_sha256),
        ("rollout_sha256", run.rollout_sha256),
    ):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(f"Invalid parallel capture SHA-256 for {name}")
    if not config.workers:
        raise ValueError("Parallel capture requires at least one worker")
    worker_ids = [worker.worker_id for worker in config.workers]
    if len(worker_ids) != len(set(worker_ids)):
        raise ValueError("Parallel capture worker IDs must be unique")
    expected_start = run.initial_shard_count * run.shard_rollout_count
    for worker in config.workers:
        if worker.record_start != expected_start:
            raise ValueError("Parallel capture worker ranges are not contiguous")
        if worker.record_end <= worker.record_start:
            raise ValueError("Parallel capture worker range is empty")
        if (worker.record_end - worker.record_start) % run.shard_rollout_count:
            raise ValueError("Parallel capture worker range must contain full shards")
        expected_start = worker.record_end
    if expected_start != run.total_record_count:
        raise ValueError("Parallel capture worker ranges do not cover all records")


def worker_by_id(
    config: ParallelCaptureConfig, worker_id: str
) -> ParallelCaptureWorkerConfig:
    """Return one configured capture worker."""
    matches = [worker for worker in config.workers if worker.worker_id == worker_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown parallel capture worker: {worker_id}")
    return matches[0]
