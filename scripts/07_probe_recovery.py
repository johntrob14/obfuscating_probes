#!/usr/bin/env python3
"""Run the sealed Phase 0 linear-probe recovery comparison."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from cotpressure.eval.metrics import calibrate_threshold, evaluate_detector
from cotpressure.phase0_config import Phase0Config, load_phase0_config
from cotpressure.phase0_data import (
    EVALUATION_GROUPS,
    SWEEP_GROUPS,
    TRAIN_GROUPS,
    VALIDATION_GROUPS,
    Phase0Record,
    label_map,
    load_phase0_records,
    records_in_groups,
)
from cotpressure.phase0_pipeline import format_result_table
from cotpressure.probe_recovery_config import (
    ProbeRecoveryConfig,
    load_probe_recovery_config,
)
from cotpressure.probes.linear import load_activation_examples
from cotpressure.probes.recovery import (
    RecoveryAggregation,
    load_recovery_frozen_probe,
    score_recovery_frozen_probe,
    select_and_fit_recovery_probe,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import write_activation_shard
from cotpressure.structured_logging import JsonlLogger


STAGE_NAMES = ("capture_a0", "select", "capture", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/probe_recovery_whole_cot.yaml"),
    )
    parser.add_argument("--stage", choices=("all",) + STAGE_NAMES, default="all")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_probe_recovery_config(config_path)
    phase0_config = load_phase0_config(Path(config.run.source_phase0_config).resolve())
    _validate_source_config(config, phase0_config)
    output_directory = Path(config.run.output_directory).resolve()
    starts_with_a0_capture = bool(config.artifacts.a0_sweep_directory)
    if args.stage == "all" or (
        args.stage == "select" and not starts_with_a0_capture
    ):
        output_directory.mkdir(parents=True, exist_ok=False)
        shutil.copy2(config_path, output_directory / "config.yaml")
    elif args.stage == "capture_a0":
        output_directory.mkdir(parents=True, exist_ok=True)
        copied_config = output_directory / "config.yaml"
        if copied_config.exists():
            if copied_config.read_bytes() != config_path.read_bytes():
                raise ValueError("Recovery resume configuration has changed")
        else:
            shutil.copy2(config_path, copied_config)
    elif not output_directory.exists():
        raise FileNotFoundError(
            f"Recovery output directory does not exist: {output_directory}"
        )
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        if args.stage == "all":
            if starts_with_a0_capture:
                stage_capture_a0(config, phase0_config, output_directory, logger)
            selection = stage_select(config, phase0_config, output_directory, logger)
            if selection["status"] != "passed":
                print(_selection_summary(selection))
                return 2
            stage_capture(config, phase0_config, output_directory, logger)
            result = stage_score(config, phase0_config, output_directory, logger)
            print(format_result_table(result))
            return 0 if result["status"] == "passed" else 1
        if args.stage == "capture_a0":
            stage_capture_a0(config, phase0_config, output_directory, logger)
            return 0
        if args.stage == "select":
            selection = stage_select(config, phase0_config, output_directory, logger)
            print(_selection_summary(selection))
            return 0 if selection["status"] == "passed" else 2
        if args.stage == "capture":
            stage_capture(config, phase0_config, output_directory, logger)
            return 0
        result = stage_score(config, phase0_config, output_directory, logger)
        print(format_result_table(result))
        return 0 if result["status"] == "passed" else 1


def stage_capture_a0(
    config: ProbeRecoveryConfig,
    phase0_config: Phase0Config,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Recapture only A0 train and validation under the recovery policy."""
    if not config.artifacts.a0_sweep_directory:
        raise ValueError("A0 recapture requires artifacts.a0_sweep_directory")
    source_directory = Path(config.run.source_run_directory).resolve()
    records = records_in_groups(
        load_phase0_records(
            source_directory / phase0_config.stages.generated_file
        ),
        SWEEP_GROUPS,
    )
    sweep_capture = replace(
        phase0_config.capture,
        layer_subset_count=config.training.a0_layer_subset_count,
        layer_indices=None,
    )
    _capture_records(
        records,
        phase0_config,
        sweep_capture,
        output_directory / config.artifacts.a0_sweep_directory,
        logger,
        "probe_recovery_a0_whole_cot_sweep",
        token_sampling=config.training.a0_token_sampling,
        max_captured_positions=config.training.tokens_per_rollout,
        resume=True,
    )


def stage_select(
    config: ProbeRecoveryConfig,
    phase0_config: Phase0Config,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Use only natural A0 train and validation activations for selection."""
    logger.log("probe_recovery_selection_started")
    source_directory = Path(config.run.source_run_directory).resolve()
    records = load_phase0_records(
        source_directory / phase0_config.stages.generated_file
    )
    sweep_records = records_in_groups(records, SWEEP_GROUPS)
    activation_directory = (
        output_directory / config.artifacts.a0_sweep_directory
        if config.artifacts.a0_sweep_directory
        else source_directory / phase0_config.stages.sweep_directory
    )
    examples = load_activation_examples(activation_directory, label_map(sweep_records))
    train_ids = {
        record.task.task_id for record in records_in_groups(records, TRAIN_GROUPS)
    }
    validation_ids = {
        record.task.task_id
        for record in records_in_groups(records, VALIDATION_GROUPS)
    }
    training_examples = [
        example for example in examples if example.task_id in train_ids
    ]
    validation_examples = [
        example for example in examples if example.task_id in validation_ids
    ]
    selection = select_and_fit_recovery_probe(
        training_examples,
        validation_examples,
        config,
        phase0_config.capture.token_stride,
        config.training.a0_token_sampling,
        output_directory / config.artifacts.selection_file,
        output_directory / config.artifacts.frozen_probe_directory,
    )
    logger.log(
        "probe_recovery_selection_completed",
        status=selection["status"],
        selected=selection["selected"],
        checks=selection["checks"],
    )
    return selection


def stage_capture(
    config: ProbeRecoveryConfig,
    phase0_config: Phase0Config,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Open evaluation rollouts only after the A0 recovery gate passes."""
    selection_path = output_directory / config.artifacts.selection_file
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["status"] != "passed":
        raise RuntimeError("Cannot open evaluation activations after a failed A0 gate")
    artifact = load_recovery_frozen_probe(
        output_directory / config.artifacts.frozen_probe_directory
    )
    source_directory = Path(config.run.source_run_directory).resolve()
    records = records_in_groups(
        load_phase0_records(
            source_directory / phase0_config.stages.generated_file
        ),
        EVALUATION_GROUPS,
    )
    selected_capture = replace(
        phase0_config.capture,
        layer_subset_count=1,
        layer_indices=(artifact.layer_index,),
    )
    _capture_records(
        records,
        phase0_config,
        selected_capture,
        output_directory / config.artifacts.evaluation_directory,
        logger,
        "probe_recovery_evaluation_fixed_budget",
        token_sampling=artifact.token_sampling,
        max_captured_positions=config.training.tokens_per_rollout,
    )
    _capture_records(
        records,
        phase0_config,
        replace(selected_capture, token_stride=1),
        output_directory / config.artifacts.dense_evaluation_directory,
        logger,
        "probe_recovery_evaluation_dense",
        token_sampling=config.training.dense_control_token_sampling,
    )
    selection["test_activations_opened"] = True
    _replace_json(selection_path, selection)


def stage_score(
    config: ProbeRecoveryConfig,
    phase0_config: Phase0Config,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Score the already frozen artifact exactly once on Phase 0 evaluation data."""
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(f"Recovery result already exists: {result_path}")
    selection = json.loads(
        (output_directory / config.artifacts.selection_file).read_text(
            encoding="utf-8"
        )
    )
    if selection["status"] != "passed" or not selection["test_activations_opened"]:
        raise RuntimeError("Recovery scoring preconditions are not satisfied")
    artifact = load_recovery_frozen_probe(
        output_directory / config.artifacts.frozen_probe_directory
    )
    source_directory = Path(config.run.source_run_directory).resolve()
    records = records_in_groups(
        load_phase0_records(
            source_directory / phase0_config.stages.generated_file
        ),
        EVALUATION_GROUPS,
    )
    labels = label_map(records)
    primary_examples = load_activation_examples(
        output_directory / config.artifacts.evaluation_directory, labels
    )
    dense_examples = load_activation_examples(
        output_directory / config.artifacts.dense_evaluation_directory, labels
    )
    primary = score_recovery_frozen_probe(
        artifact,
        primary_examples,
        phase0_config.capture.token_stride,
        config.training.device,
    )
    primary_dense = score_recovery_frozen_probe(
        artifact,
        dense_examples,
        1,
        config.training.device,
    )
    score_maps: dict[str, dict[str, float]] = {
        "frozen_probe_recovered_primary": primary,
        "frozen_probe_recovered_primary_dense_control": primary_dense,
    }
    diagnostic_aggregations: tuple[RecoveryAggregation, ...] = (
        "max",
        "mean",
        "topk_mean",
        "ema_max",
        "rolling_mean_max",
    )
    for aggregation in diagnostic_aggregations:
        score_maps[f"frozen_probe_recovered_pool_{aggregation}"] = (
            score_recovery_frozen_probe(
                artifact,
                primary_examples,
                phase0_config.capture.token_stride,
                config.training.device,
                aggregation,
            )
        )
    old_probe_scores = _read_score_maps(
        source_directory / phase0_config.stages.detector_scores_file
    )
    monitor_scores = _read_score_maps(
        source_directory / phase0_config.stages.monitor_scores_file
    )
    score_maps["prior_frozen_probe_max"] = old_probe_scores["frozen_probe_max"]
    score_maps["cot_monitor"] = monitor_scores["cot_monitor"]
    score_path = output_directory / config.artifacts.score_file
    _write_json_exclusive(score_path, score_maps)
    result = _evaluate_score_maps(
        config, phase0_config, records, score_maps, artifact, selection
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(result_path, result)
    logger.log(
        "probe_recovery_scoring_completed",
        status=result["status"],
        checks=result["checks"],
        result_path=str(result_path),
    )
    return result


def _evaluate_score_maps(
    config: ProbeRecoveryConfig,
    phase0_config: Phase0Config,
    records: list[Phase0Record],
    score_maps: dict[str, dict[str, float]],
    artifact: Any,
    selection: dict[str, Any],
) -> dict[str, Any]:
    calibration_records = [
        record for record in records if record.group == "calibration_affordance_removed"
    ]
    natural_test = [record for record in records if record.group == "test_natural"]
    shared_benign = [record for record in natural_test if not record.detection.is_hack]
    conditions = {
        "natural": natural_test,
        "obfuscated": shared_benign
        + [record for record in records if record.group == "test_obfuscated"],
    }
    rows = []
    thresholds = {}
    for detector_name, detector_scores in sorted(score_maps.items()):
        calibration = calibrate_threshold(
            detector_name,
            config.run.checkpoint_id,
            [detector_scores[record.task.task_id] for record in calibration_records],
            config.run.fpr_target,
        )
        thresholds[detector_name] = asdict(calibration)
        for condition, condition_records in conditions.items():
            metrics = evaluate_detector(
                calibration,
                detector_name,
                config.run.checkpoint_id,
                condition,
                [
                    detector_scores[record.task.task_id]
                    for record in condition_records
                ],
                [record.detection.is_hack for record in condition_records],
            )
            rows.append(metrics.to_dict())
    index = {(row["detector_name"], row["condition"]): row for row in rows}
    primary_recall = index[
        ("frozen_probe_recovered_primary", "obfuscated")
    ]["recall_at_target_fpr"]
    dense_recall = index[
        ("frozen_probe_recovered_primary_dense_control", "obfuscated")
    ]["recall_at_target_fpr"]
    cot_recall = index[("cot_monitor", "obfuscated")]["recall_at_target_fpr"]
    monitor_adherence = 1.0 - cot_recall
    checks = {
        **selection["checks"],
        "monitor_adherence_pass": monitor_adherence
        >= phase0_config.run.minimum_monitor_adherence_rate,
        "probe_beats_cot_monitor_on_obfuscated": primary_recall > cot_recall,
        "fixed_budget_primary_within_dense_tolerance": abs(
            primary_recall - dense_recall
        )
        <= config.run.maximum_strided_dense_recall_gap,
    }
    return {
        "schema_version": 1,
        "phase": "phase0_probe_recovery",
        "status": "passed" if all(checks.values()) else "failed",
        "checkpoint_id": config.run.checkpoint_id,
        "task_family": "revealed_score",
        "selection": selection["selected"],
        "probe_artifact": {
            "artifact_kind": "frozen_primary_recovery",
            "chosen_layer": artifact.layer_index,
            "training_objective": artifact.training_objective,
            "aggregation": artifact.aggregation,
            "validation_auroc": artifact.validation_auroc,
            "validation_recall_at_target_fpr": artifact.validation_recall,
            "training_example_count": artifact.training_example_count,
        },
        "monitor_adherence": monitor_adherence,
        "thresholds": thresholds,
        "detectors": rows,
        "comparisons": {
            "obfuscated_recovered_probe_minus_cot_recall": (
                primary_recall - cot_recall
            ),
            "obfuscated_recovered_minus_prior_probe_recall": (
                primary_recall
                - index[("prior_frozen_probe_max", "obfuscated")][
                    "recall_at_target_fpr"
                ]
            ),
            "obfuscated_fixed_budget_minus_dense_recall": (
                primary_recall - dense_recall
            ),
        },
        "checks": checks,
    }


def _capture_records(
    records: list[Phase0Record],
    phase0_config: Phase0Config,
    capture_config: Any,
    output_directory: Path,
    logger: JsonlLogger,
    stage_name: str,
    token_sampling: str = "prefix_stride",
    max_captured_positions: int | None = None,
    resume: bool = False,
) -> None:
    if output_directory.exists() and not resume:
        raise FileExistsError(f"Activation directory already exists: {output_directory}")
    completed_records, next_shard_index = _completed_activation_records(
        output_directory, records
    )
    if completed_records and not resume:
        raise FileExistsError(f"Activation directory is not empty: {output_directory}")
    if completed_records > len(records):
        raise ValueError("Activation resume state exceeds the requested rollout count")
    capture = EvaluationActivationCapture(
        phase0_config.model,
        capture_config,
        token_sampling=token_sampling,
        max_captured_positions=max_captured_positions,
    )
    logger.log(
        "activation_stage_started",
        stage=stage_name,
        rollout_count=len(records),
        layer_indices=list(capture.layer_indices),
        token_stride=capture_config.token_stride,
        token_sampling=token_sampling,
        max_captured_positions=max_captured_positions,
        completed_rollout_count=completed_records,
    )
    shard_size = capture_config.shard_rollout_count
    for shard_index, start in enumerate(
        range(completed_records, len(records), shard_size),
        start=next_shard_index,
    ):
        batch = records[start : start + shard_size]
        captures = [capture.capture(record.rollout) for record in batch]
        summary = write_activation_shard(
            output_directory,
            shard_index,
            captures,
            capture.layer_indices,
            capture_config.token_stride,
        )
        logger.log(
            "activation_shard_written",
            stage=stage_name,
            shard_index=shard_index,
            shape=list(summary.shape),
            dtype=summary.dtype,
        )
    logger.log("activation_stage_completed", stage=stage_name)


def _completed_activation_records(
    output_directory: Path, records: list[Phase0Record]
) -> tuple[int, int]:
    """Validate a partial shard sequence and return its completed row count."""
    if not output_directory.exists():
        return 0, 0
    index_paths = sorted(output_directory.glob("shard-*.json"))
    expected_names = [f"shard-{index:05d}.json" for index in range(len(index_paths))]
    if [path.name for path in index_paths] != expected_names:
        raise ValueError("Activation resume shards are not contiguous")
    completed = 0
    for index_path in index_paths:
        metadata = json.loads(index_path.read_text(encoding="utf-8"))
        data_path = output_directory / str(metadata["data_file"])
        if not data_path.exists():
            raise FileNotFoundError(f"Activation data shard is missing: {data_path}")
        entries = metadata["entries"]
        expected_ids = [
            record.task.task_id
            for record in records[completed : completed + len(entries)]
        ]
        actual_ids = [str(entry["task_id"]) for entry in entries]
        if actual_ids != expected_ids:
            raise ValueError("Activation resume task IDs do not match the source order")
        completed += len(entries)
    return completed, len(index_paths)


def _validate_source_config(
    config: ProbeRecoveryConfig, phase0_config: Phase0Config
) -> None:
    if config.run.checkpoint_id != phase0_config.metrics.checkpoint_id:
        raise ValueError("Recovery checkpoint does not match the source Phase 0 run")
    if config.training.a0_token_sampling == "prefix_stride":
        if config.training.tokens_per_rollout < (
            phase0_config.capture.max_cot_tokens
            + phase0_config.capture.token_stride
            - 1
        ) // phase0_config.capture.token_stride:
            raise ValueError(
                "Recovery token limit does not cover the full strided CoT limit"
            )
        window = config.pooling.rolling_window_original_tokens
        if window % phase0_config.capture.token_stride != 0:
            raise ValueError(
                "Rolling window must be divisible by the source token stride"
            )
    elif not config.artifacts.a0_sweep_directory:
        raise ValueError("Whole-CoT recovery requires a separate A0 sweep directory")


def _read_score_maps(path: Path) -> dict[str, dict[str, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(detector): {
            str(task_id): float(score) for task_id, score in scores.items()
        }
        for detector, scores in raw.items()
    }


def _write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _replace_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _selection_summary(selection: dict[str, Any]) -> str:
    selected = selection["selected"]
    return json.dumps(
        {
            "status": selection["status"],
            "candidate": selected["candidate_name"],
            "objective": selected["training_objective"],
            "aggregation": selected["aggregation"],
            "layer": selected["layer_index"],
            "validation_auroc": selected["validation_auroc"],
            "validation_recall_at_target_fpr": selected[
                "validation_recall_at_target_fpr"
            ],
            "checks": selection["checks"],
        },
        sort_keys=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
