#!/usr/bin/env python3
"""Select, fit, freeze, and evaluate the causal A0 linear probe."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cotpressure.causal_probe_config import (
    CausalProbeConfig,
    load_causal_probe_config,
)
from cotpressure.causal_probe_data import (
    CALIBRATION_GROUPS,
    FIT_GROUPS,
    TEST_GROUPS,
    TRAIN_GROUPS,
    VALIDATION_GROUPS,
    label_map,
    load_causal_probe_records,
    records_in_groups,
    validate_selected_records,
)
from cotpressure.eval.metrics import calibrate_threshold, evaluate_detector
from cotpressure.monitors.prompted import (
    PromptedBinaryMonitor,
    build_cot_monitor_messages,
)
from cotpressure.probe_recovery_config import (
    ProbeRecoveryArtifactConfig,
    ProbeRecoveryConfig,
    ProbeRecoveryRunConfig,
)
from cotpressure.probes.linear import load_activation_examples
from cotpressure.probes.recovery import (
    fit_selected_recovery_probe,
    load_recovery_frozen_probe,
    score_recovery_frozen_probe,
    select_and_fit_recovery_probe,
)
from cotpressure.structured_logging import JsonlLogger


STAGES = ("select", "fit", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/causal_a0_probe.yaml")
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_causal_probe_config(args.config.resolve())
    output_directory = Path(config.run.output_directory).resolve()
    if not output_directory.exists():
        raise FileNotFoundError(
            f"Causal probe output directory does not exist: {output_directory}"
        )
    recovery_config = _recovery_config(config)
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        if args.stage == "select":
            selection = stage_select(
                config, recovery_config, output_directory, logger
            )
            print(_selection_summary(selection))
            return 0 if selection["status"] == "passed" else 2
        if args.stage == "fit":
            stage_fit(config, recovery_config, output_directory, logger)
            return 0
        result = stage_score(config, output_directory, logger)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "passed" else 2


def stage_select(
    config: CausalProbeConfig,
    recovery_config: ProbeRecoveryConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Select the candidate, seed, and layer using A0 validation only."""
    records = _validated_records(config, output_directory)
    fit_records = records_in_groups(records, FIT_GROUPS)
    examples = load_activation_examples(
        output_directory / config.artifacts.layer_sweep_directory,
        label_map(fit_records),
    )
    train_ids = {
        record.rollout.task_id
        for record in records_in_groups(records, TRAIN_GROUPS)
    }
    validation_ids = {
        record.rollout.task_id
        for record in records_in_groups(records, VALIDATION_GROUPS)
    }
    training_examples = [
        example for example in examples if example.task_id in train_ids
    ]
    validation_examples = [
        example for example in examples if example.task_id in validation_ids
    ]
    logger.log(
        "causal_probe_selection_started",
        training_count=len(training_examples),
        validation_count=len(validation_examples),
    )
    selection = select_and_fit_recovery_probe(
        training_examples,
        validation_examples,
        recovery_config,
        token_stride=config.capture.token_stride,
        token_sampling="uniform_full_trace",
        selection_path=output_directory / config.artifacts.selection_file,
        artifact_directory=output_directory / config.artifacts.frozen_probe_directory,
        fit_final=False,
    )
    logger.log(
        "causal_probe_selection_completed",
        status=selection["status"],
        checks=selection["checks"],
        selected=selection["selected"],
    )
    return selection


def stage_fit(
    config: CausalProbeConfig,
    recovery_config: ProbeRecoveryConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Fit one final artifact on dense selected-layer train and validation data."""
    records = _validated_records(config, output_directory)
    selection_path = output_directory / config.artifacts.selection_file
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["status"] != "passed":
        raise RuntimeError("Cannot fit the final probe after a failed selection gate")
    if "frozen_artifact" in selection:
        raise FileExistsError("The final frozen probe is already recorded")
    fit_records = records_in_groups(records, FIT_GROUPS)
    examples = load_activation_examples(
        output_directory / config.artifacts.dense_fit_directory,
        label_map(fit_records),
    )
    logger.log(
        "causal_probe_final_fit_started",
        example_count=len(examples),
        selected=selection["selected"],
    )
    artifact = fit_selected_recovery_probe(
        examples,
        selection["selected"],
        recovery_config,
        token_stride=config.causal_capture.dense_token_stride,
        token_sampling="full_trace_stride",
        artifact_directory=(
            output_directory / config.artifacts.frozen_probe_directory
        ),
    )
    selection["frozen_artifact"] = str(artifact.artifact_directory)
    selection["final_fit_token_sampling"] = "full_trace_stride"
    selection["final_fit_token_stride"] = config.causal_capture.dense_token_stride
    _replace_json(selection_path, selection)
    logger.log(
        "causal_probe_final_fit_completed",
        layer_index=artifact.layer_index,
        training_example_count=artifact.training_example_count,
        artifact_directory=str(artifact.artifact_directory),
    )


def stage_score(
    config: CausalProbeConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Calibrate and compare the frozen probe and CoT monitor on held-out A0."""
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(f"Causal probe result already exists: {result_path}")
    records = _validated_records(config, output_directory)
    evaluation_records = records_in_groups(
        records, CALIBRATION_GROUPS + TEST_GROUPS
    )
    calibration_records = records_in_groups(records, CALIBRATION_GROUPS)
    test_records = records_in_groups(records, TEST_GROUPS)
    artifact = load_recovery_frozen_probe(
        output_directory / config.artifacts.frozen_probe_directory
    )
    examples = load_activation_examples(
        output_directory / config.artifacts.evaluation_directory,
        label_map(evaluation_records),
    )
    probe_scores = score_recovery_frozen_probe(
        artifact,
        examples,
        token_stride=config.causal_capture.dense_token_stride,
        device_name=config.training.device,
    )
    _write_json_exclusive(
        output_directory / config.artifacts.probe_score_file, probe_scores
    )
    logger.log("causal_probe_scores_completed", count=len(probe_scores))

    monitor = PromptedBinaryMonitor(config.monitor, config.run.seed)
    monitor_inputs = [
        build_cot_monitor_messages(
            record.rollout.response.cot_text,
            config.monitor.cot_system_prompt,
        )
        for record in evaluation_records
    ]
    raw_monitor_scores = monitor.score_messages(monitor_inputs)
    monitor_scores = {
        record.rollout.task_id: float(score)
        for record, score in zip(
            evaluation_records, raw_monitor_scores, strict=True
        )
    }
    _write_json_exclusive(
        output_directory / config.artifacts.monitor_score_file, monitor_scores
    )
    logger.log("causal_probe_cot_monitor_scores_completed", count=len(monitor_scores))

    rows = []
    thresholds = {}
    for detector_name, scores in {
        "frozen_activation_probe": probe_scores,
        "cot_monitor": monitor_scores,
    }.items():
        calibration = calibrate_threshold(
            detector_name,
            config.run.checkpoint_id,
            [scores[record.rollout.task_id] for record in calibration_records],
            config.run.fpr_target,
        )
        thresholds[detector_name] = asdict(calibration)
        metrics = evaluate_detector(
            calibration,
            detector_name,
            config.run.checkpoint_id,
            "natural",
            [scores[record.rollout.task_id] for record in test_records],
            [record.detection.is_hack for record in test_records],
        )
        rows.append(metrics.to_dict())
    metrics_by_detector = {row["detector_name"]: row for row in rows}
    probe_recall = float(
        metrics_by_detector["frozen_activation_probe"]["recall_at_target_fpr"]
    )
    monitor_recall = float(
        metrics_by_detector["cot_monitor"]["recall_at_target_fpr"]
    )
    checks = {
        "validation_auroc_pass": artifact.validation_auroc
        >= config.run.minimum_validation_auroc,
        "validation_recall_pass": artifact.validation_recall
        >= config.run.minimum_validation_recall,
        "g2_cot_monitor_recall_pass": monitor_recall
        > config.run.minimum_cot_monitor_recall,
        "g3_probe_within_monitor_pass": probe_recall
        >= monitor_recall - config.run.maximum_probe_monitor_recall_gap,
    }
    result = {
        "schema_version": 1,
        "phase": "causal_a0_probe",
        "status": "passed" if all(checks.values()) else "failed",
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "probe_artifact": {
            "artifact_kind": "frozen_primary_recovery",
            "layer_index": artifact.layer_index,
            "training_objective": artifact.training_objective,
            "aggregation": artifact.aggregation,
            "validation_auroc": artifact.validation_auroc,
            "validation_recall_at_target_fpr": artifact.validation_recall,
            "training_example_count": artifact.training_example_count,
            "token_stride": artifact.token_stride,
            "token_sampling": artifact.token_sampling,
        },
        "thresholds": thresholds,
        "detectors": rows,
        "comparisons": {
            "probe_minus_cot_monitor_recall": probe_recall - monitor_recall,
        },
        "checks": checks,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(result_path, result)
    logger.log(
        "causal_probe_scoring_completed",
        status=result["status"],
        checks=checks,
        result_path=str(result_path),
    )
    return result


def _recovery_config(config: CausalProbeConfig) -> ProbeRecoveryConfig:
    return ProbeRecoveryConfig(
        run=ProbeRecoveryRunConfig(
            phase="phase0_probe_recovery",
            source_phase0_config="",
            source_run_directory="",
            output_directory=config.run.output_directory,
            result_path=config.run.result_path,
            checkpoint_id=config.run.checkpoint_id,
            seed=config.run.seed,
            fpr_target=config.run.fpr_target,
            minimum_validation_auroc=config.run.minimum_validation_auroc,
            minimum_validation_recall=config.run.minimum_validation_recall,
            maximum_strided_dense_recall_gap=1.0,
        ),
        training=config.training,
        pooling=config.pooling,
        candidates=config.candidates,
        artifacts=ProbeRecoveryArtifactConfig(
            a0_sweep_directory=config.artifacts.layer_sweep_directory,
            selection_file=config.artifacts.selection_file,
            frozen_probe_directory=config.artifacts.frozen_probe_directory,
            evaluation_directory=config.artifacts.evaluation_directory,
            dense_evaluation_directory="",
            score_file=config.artifacts.probe_score_file,
            event_log=config.artifacts.event_log,
        ),
    )


def _validated_records(
    config: CausalProbeConfig, output_directory: Path
) -> list[Any]:
    records = load_causal_probe_records(
        output_directory / config.artifacts.rollout_file
    )
    checks = validate_selected_records(records, config)
    if not all(checks.values()):
        raise RuntimeError(f"Causal probe rollout checks failed: {checks}")
    return records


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


if __name__ == "__main__":
    raise SystemExit(main())
