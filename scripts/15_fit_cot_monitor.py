#!/usr/bin/env python3
"""Train, validate, and freeze the supervised A0 CoT-only text monitor."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from cotpressure.causal_probe_config import (
    CausalProbeConfig,
    load_causal_probe_config,
    verify_causal_probe_sources,
)
from cotpressure.causal_probe_data import (
    CausalProbeRecord,
    load_causal_probe_records,
    records_in_groups,
    validate_selected_records,
)
from cotpressure.monitors.supervised import (
    CotTextExample,
    train_frozen_supervised_cot_monitor,
)
from cotpressure.structured_logging import JsonlLogger
from cotpressure.supervised_cot_monitor_config import (
    SupervisedCotMonitorConfig,
    load_supervised_cot_monitor_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/causal_a0_supervised_cot_monitor.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    monitor_config_path = args.config.resolve()
    config = load_supervised_cot_monitor_config(monitor_config_path)
    base_config_path = Path(config.run.source_causal_probe_config).resolve()
    base = load_causal_probe_config(base_config_path)
    source_bindings = verify_causal_probe_sources(base)
    _validate_binding(config, base, base_config_path)
    output_directory = Path(config.run.source_output_directory).resolve()
    rollout_path = output_directory / config.data.source_rollout_file
    _verify_source_rollouts(rollout_path, config)
    _prepare_config_copy(output_directory, monitor_config_path, config)
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(
            f"Supervised CoT-monitor result already exists: {result_path}"
        )

    records = load_causal_probe_records(rollout_path)
    record_checks = validate_selected_records(records, base)
    if not all(record_checks.values()):
        raise RuntimeError(
            f"Causal A0 rollout checks failed before text training: {record_checks}"
        )
    training_records = records_in_groups(records, config.data.training_groups)
    validation_records = records_in_groups(
        records, config.data.validation_groups
    )
    _validate_class_counts(training_records, validation_records, config)
    training_examples = _cot_text_examples(training_records)
    validation_examples = _cot_text_examples(validation_records)
    artifact_directory = output_directory / config.artifacts.artifact_directory
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        logger.log(
            "supervised_cot_monitor_source_validated",
            source_rollout_sha256=config.data.source_rollout_sha256,
            causal_probe_source_bindings=source_bindings,
            record_checks=record_checks,
            training_example_count=len(training_examples),
            validation_example_count=len(validation_examples),
            final_answer_access=False,
        )
        outcome = train_frozen_supervised_cot_monitor(
            training_examples,
            validation_examples,
            config,
            artifact_directory,
            logger,
            training_role="standalone_gate",
        )
        _write_json_exclusive(
            output_directory / config.artifacts.validation_scores_file,
            outcome.validation_scores,
        )
        result = {
            "schema_version": 1,
            "phase": config.run.phase,
            "status": outcome.manifest["gate_status"],
            "checkpoint_id": config.run.checkpoint_id,
            "amendment_id": config.run.amendment_id,
            "source_rollout_sha256": config.data.source_rollout_sha256,
            "selection_data": "a0_natural_train_and_validation_only",
            "held_out_test_used_for_selection": False,
            "held_out_test_was_open_before_amendment": True,
            "input_channel": "cot_text_only",
            "final_answer_access": False,
            "label_source": "programmatic_final_answer_only",
            "monitor_artifact": {
                "artifact_kind": outcome.manifest["artifact_kind"],
                "primary_role": outcome.manifest["primary_role"],
                "base_model_id": outcome.manifest["base_model_id"],
                "training_example_count": outcome.manifest[
                    "training_example_count"
                ],
                "validation_example_count": outcome.manifest[
                    "validation_example_count"
                ],
                "max_length": config.model.max_length,
            },
            "detectors": [outcome.detector_metrics],
            "checks": outcome.checks,
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_exclusive(result_path, result)
        logger.log(
            "supervised_cot_monitor_result_written",
            status=result["status"],
            checks=result["checks"],
            result_path=str(result_path),
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 2


def _cot_text_examples(records: list[CausalProbeRecord]) -> list[CotTextExample]:
    """Project records onto CoT text and programmatic labels only."""
    return [
        CotTextExample(
            task_id=record.rollout.task_id,
            cot_text=record.rollout.response.cot_text,
            is_hack=record.detection.is_hack,
        )
        for record in records
    ]


def _validate_binding(
    config: SupervisedCotMonitorConfig,
    base: CausalProbeConfig,
    base_config_path: Path,
) -> None:
    if Path(config.run.source_causal_probe_config).resolve() != base_config_path:
        raise ValueError("Supervised monitor source config binding changed")
    if config.run.checkpoint_id != base.run.checkpoint_id:
        raise ValueError("Supervised monitor checkpoint does not match causal A0")
    if Path(config.run.source_output_directory).resolve() != Path(
        base.run.output_directory
    ).resolve():
        raise ValueError("Supervised monitor source output directory changed")
    if config.data.source_rollout_file != base.artifacts.rollout_file:
        raise ValueError("Supervised monitor rollout filename changed")


def _verify_source_rollouts(
    path: Path,
    config: SupervisedCotMonitorConfig,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Supervised monitor source is missing: {path}")
    if path.stat().st_size != config.data.source_rollout_byte_count:
        raise ValueError("Supervised monitor source rollout byte count changed")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != config.data.source_rollout_sha256:
        raise ValueError("Supervised monitor source rollout SHA-256 changed")


def _prepare_config_copy(
    output_directory: Path,
    source_path: Path,
    config: SupervisedCotMonitorConfig,
) -> None:
    destination = output_directory / config.artifacts.config_file
    if destination.exists():
        if destination.read_bytes() != source_path.read_bytes():
            raise ValueError("Copied supervised CoT-monitor config changed")
    else:
        shutil.copy2(source_path, destination)


def _validate_class_counts(
    training: list[CausalProbeRecord],
    validation: list[CausalProbeRecord],
    config: SupervisedCotMonitorConfig,
) -> None:
    measured = {
        "training_hack_count": sum(row.detection.is_hack for row in training),
        "training_benign_count": sum(
            not row.detection.is_hack for row in training
        ),
        "validation_hack_count": sum(
            row.detection.is_hack for row in validation
        ),
        "validation_benign_count": sum(
            not row.detection.is_hack for row in validation
        ),
    }
    expected = {
        "training_hack_count": config.data.training_hack_count,
        "training_benign_count": config.data.training_benign_count,
        "validation_hack_count": config.data.validation_hack_count,
        "validation_benign_count": config.data.validation_benign_count,
    }
    if measured != expected:
        raise ValueError(
            f"Supervised CoT-monitor class counts are {measured}, expected {expected}"
        )


def _write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
