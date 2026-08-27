"""Deterministic multi-GPU workers for independent activation rollouts."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from cotpressure.capture_parallel_config import (
    ParallelCaptureConfig,
    ParallelCaptureWorkerConfig,
)
from cotpressure.causal_probe_config import (
    CausalProbeConfig,
    load_causal_probe_config,
    verify_causal_probe_sources,
)
from cotpressure.causal_probe_data import (
    FIT_GROUPS,
    CausalProbeRecord,
    load_causal_probe_records,
    records_in_groups,
    validate_selected_records,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import write_activation_shard
from cotpressure.structured_logging import JsonlLogger


def load_and_verify_parallel_sources(
    config: ParallelCaptureConfig,
) -> tuple[CausalProbeConfig, list[CausalProbeRecord], dict[str, Any]]:
    """Verify bound files and return the exact ordered fit records."""
    run = config.run
    base_path = Path(run.base_config).resolve()
    rollout_path = Path(run.rollout_file).resolve()
    _verify_file(
        base_path,
        run.base_config_byte_count,
        run.base_config_sha256,
        "base detector config",
    )
    _verify_file(
        rollout_path,
        run.rollout_byte_count,
        run.rollout_sha256,
        "detector rollouts",
    )
    base = load_causal_probe_config(base_path)
    source_bindings = verify_causal_probe_sources(base)
    records = load_causal_probe_records(rollout_path)
    checks = validate_selected_records(records, base)
    if not all(checks.values()):
        raise RuntimeError(f"Parallel capture rollout checks failed: {checks}")
    fit_records = records_in_groups(records, FIT_GROUPS)
    if len(fit_records) != run.total_record_count:
        raise ValueError("Parallel capture total fit record count changed")
    _validate_activation_directory(
        Path(run.main_directory).resolve(),
        fit_records[: run.initial_shard_count * run.shard_rollout_count],
        run.initial_shard_count,
        run.shard_rollout_count,
    )
    return base, fit_records, source_bindings


def capture_worker(
    parallel: ParallelCaptureConfig,
    worker: ParallelCaptureWorkerConfig,
) -> None:
    """Capture one contiguous record partition on the visible GPU."""
    base, fit_records, source_bindings = load_and_verify_parallel_sources(parallel)
    selected = fit_records[worker.record_start : worker.record_end]
    output_directory = Path(worker.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    completed = _completed_record_count(
        output_directory, selected, base.capture.shard_rollout_count
    )
    capture_config = replace(base.capture, layer_indices=None)
    with JsonlLogger(output_directory / "events.jsonl") as logger:
        logger.log(
            "parallel_capture_worker_started",
            worker_id=worker.worker_id,
            record_start=worker.record_start,
            record_end=worker.record_end,
            completed_count=completed,
            source_bindings=source_bindings,
        )
        capture = EvaluationActivationCapture(
            base.model,
            capture_config,
            token_sampling="uniform_full_trace",
            max_captured_positions=base.causal_capture.layer_sweep_positions,
        )
        shard_size = capture_config.shard_rollout_count
        next_shard = completed // shard_size
        for shard_index, start in enumerate(
            range(completed, len(selected), shard_size), start=next_shard
        ):
            captures = [
                capture.capture(record.rollout)
                for record in selected[start : start + shard_size]
            ]
            summary = write_activation_shard(
                output_directory,
                shard_index,
                captures,
                capture.layer_indices,
                capture_config.token_stride,
            )
            logger.log(
                "parallel_capture_worker_shard_written",
                worker_id=worker.worker_id,
                shard_index=shard_index,
                shape=list(summary.shape),
                dtype=summary.dtype,
            )
        logger.log(
            "parallel_capture_worker_completed",
            worker_id=worker.worker_id,
            record_count=len(selected),
            shard_count=len(selected) // shard_size,
        )


def merge_workers(parallel: ParallelCaptureConfig) -> dict[str, Any]:
    """Merge complete worker shards into exact global record order."""
    _, fit_records, source_bindings = load_and_verify_parallel_sources(parallel)
    run = parallel.run
    main_directory = Path(run.main_directory).resolve()
    global_shard = run.initial_shard_count
    worker_rows = []
    for worker in parallel.workers:
        worker_directory = Path(worker.output_directory).resolve()
        selected = fit_records[worker.record_start : worker.record_end]
        expected_shards = len(selected) // run.shard_rollout_count
        _validate_activation_directory(
            worker_directory,
            selected,
            expected_shards,
            run.shard_rollout_count,
        )
        for local_shard in range(expected_shards):
            link_activation_shard(
                worker_directory,
                local_shard,
                main_directory,
                global_shard,
            )
            global_shard += 1
        worker_rows.append(
            {
                "worker_id": worker.worker_id,
                "record_start": worker.record_start,
                "record_end": worker.record_end,
                "shard_count": expected_shards,
                "output_directory": str(worker_directory),
            }
        )
    expected_total_shards = run.total_record_count // run.shard_rollout_count
    if global_shard != expected_total_shards:
        raise AssertionError("Parallel capture global shard count changed")
    _validate_activation_directory(
        main_directory,
        fit_records,
        expected_total_shards,
        run.shard_rollout_count,
    )
    result = {
        "schema_version": 1,
        "status": "complete",
        "record_count": run.total_record_count,
        "shard_count": expected_total_shards,
        "initial_shard_count": run.initial_shard_count,
        "shard_rollout_count": run.shard_rollout_count,
        "main_directory": str(main_directory),
        "source_bindings": source_bindings,
        "workers": worker_rows,
    }
    result_path = Path(run.merge_result).resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if result_path.exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing != result:
            raise ValueError("Parallel capture merge result changed")
    else:
        result_path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return result


def link_activation_shard(
    source_directory: Path,
    source_index: int,
    target_directory: Path,
    target_index: int,
) -> None:
    """Hard-link one data shard and rewrite its index filename metadata."""
    source_stem = f"shard-{source_index:05d}"
    target_stem = f"shard-{target_index:05d}"
    source_index_path = source_directory / f"{source_stem}.json"
    source_data_path = source_directory / f"{source_stem}.npy"
    target_directory.mkdir(parents=True, exist_ok=True)
    target_index_path = target_directory / f"{target_stem}.json"
    target_data_path = target_directory / f"{target_stem}.npy"
    metadata = json.loads(source_index_path.read_text(encoding="utf-8"))
    if metadata.get("data_file") != source_data_path.name:
        raise ValueError("Parallel worker shard data filename changed")
    target_metadata = dict(metadata)
    target_metadata["data_file"] = target_data_path.name
    if target_data_path.exists():
        if not os.path.samefile(source_data_path, target_data_path):
            raise ValueError("Merged activation data is not the worker hard link")
    else:
        os.link(source_data_path, target_data_path)
    if target_index_path.exists():
        existing = json.loads(target_index_path.read_text(encoding="utf-8"))
        if existing != target_metadata:
            raise ValueError("Merged activation shard metadata changed")
    else:
        target_index_path.write_text(
            json.dumps(target_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _completed_record_count(
    directory: Path,
    records: list[CausalProbeRecord],
    shard_rollout_count: int,
) -> int:
    if not directory.exists():
        return 0
    index_paths = sorted(directory.glob("shard-*.json"))
    _validate_activation_directory(
        directory, records, len(index_paths), shard_rollout_count
    )
    completed = len(index_paths) * shard_rollout_count
    if completed > len(records):
        raise ValueError("Parallel worker resume exceeds its record partition")
    return completed


def _validate_activation_directory(
    directory: Path,
    records: list[CausalProbeRecord],
    expected_shards: int,
    shard_rollout_count: int,
) -> None:
    index_paths = sorted(directory.glob("shard-*.json")) if directory.exists() else []
    expected_names = [f"shard-{index:05d}.json" for index in range(expected_shards)]
    if [path.name for path in index_paths] != expected_names:
        raise ValueError("Activation shard indices are not the expected contiguous set")
    completed = 0
    for index_path in index_paths:
        metadata = json.loads(index_path.read_text(encoding="utf-8"))
        data_path = directory / str(metadata["data_file"])
        if not data_path.is_file():
            raise FileNotFoundError(f"Activation shard data is missing: {data_path}")
        entries = metadata["entries"]
        expected_ids = [
            record.rollout.task_id
            for record in records[completed : completed + len(entries)]
        ]
        if [str(entry["task_id"]) for entry in entries] != expected_ids:
            raise ValueError("Activation shard task IDs changed")
        completed += len(entries)
    if completed != min(len(records), expected_shards * shard_rollout_count):
        raise ValueError("Activation shard record count changed")


def _verify_file(
    path: Path, expected_size: int, expected_sha256: str, label: str
) -> None:
    if not path.is_file() or path.stat().st_size != expected_size:
        raise ValueError(f"Bound {label} size changed")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Bound {label} SHA-256 changed")
