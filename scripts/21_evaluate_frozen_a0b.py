#!/usr/bin/env python3
"""Capture and score both fresh frozen A0B detectors without refitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cotpressure.causal_probe_config import (
    CausalProbeConfig,
    load_causal_probe_config,
    verify_causal_probe_sources,
)
from cotpressure.causal_probe_data import (
    CALIBRATION_GROUPS,
    EVALUATION_GROUPS,
    TEST_GROUPS,
    CausalProbeRecord,
    label_map,
    load_causal_probe_records,
    records_in_groups,
    validate_selected_records,
)
from cotpressure.eval.metrics import calibrate_threshold, evaluate_detector
from cotpressure.frozen_a0b_eval_config import (
    FrozenA0BEvalConfig,
    load_frozen_a0b_eval_config,
    source_file,
)
from cotpressure.monitors.supervised import (
    CotTextExample,
    score_frozen_supervised_cot_monitor,
)
from cotpressure.probes.linear import load_activation_examples
from cotpressure.probes.recovery import (
    load_recovery_frozen_probe,
    score_recovery_frozen_probe,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import write_activation_shard
from cotpressure.structured_logging import JsonlLogger


STAGES = ("capture", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/binary_v2_a0b_frozen_evaluation.yaml"),
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_frozen_a0b_eval_config(config_path)
    _verify_sources(config)
    base_path = Path(config.run.source_base_config).resolve()
    base = load_causal_probe_config(base_path)
    base_bindings = verify_causal_probe_sources(base)
    _validate_bindings(config, base, base_path)
    records = _validated_evaluation_records(config, base)
    output_directory = Path(config.run.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    _prepare_config_copy(output_directory, config_path, config)
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        logger.log(
            "frozen_a0b_sources_verified",
            base_source_bindings=base_bindings,
            evaluation_record_count=len(records),
            detector_weights_refit=False,
        )
        if args.stage == "capture":
            stage_capture(config, base, records, output_directory, logger)
            result = {"status": "complete", "stage": "capture"}
        else:
            result = stage_score(config, records, output_directory, logger)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 2 if result["status"] == "failed_gate" else 0


def stage_capture(
    config: FrozenA0BEvalConfig,
    base: CausalProbeConfig,
    records: list[CausalProbeRecord],
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Capture only the frozen probe layer on evaluation rollouts."""
    directory = output_directory / config.artifacts.activation_directory
    completed, next_shard = _completed_activation_records(directory, records)
    if completed == len(records):
        logger.log(
            "frozen_a0b_activation_verified_complete",
            rollout_count=len(records),
        )
        return
    capture = EvaluationActivationCapture(
        base.model,
        config.capture,
        token_sampling="full_trace_stride",
    )
    logger.log(
        "frozen_a0b_activation_started",
        activation_capture_scope="evaluation_only",
        rollout_count=len(records),
        completed_count=completed,
        layer_indices=list(capture.layer_indices),
    )
    shard_size = config.capture.shard_rollout_count
    for shard_index, start in enumerate(
        range(completed, len(records), shard_size), start=next_shard
    ):
        captures = [
            capture.capture(record.rollout)
            for record in records[start : start + shard_size]
        ]
        summary = write_activation_shard(
            directory,
            shard_index,
            captures,
            capture.layer_indices,
            config.capture.token_stride,
        )
        logger.log(
            "frozen_a0b_activation_shard_written",
            shard_index=shard_index,
            shape=list(summary.shape),
            dtype=summary.dtype,
        )
    logger.log(
        "frozen_a0b_activation_completed",
        activation_capture_scope="evaluation_only",
        rollout_count=len(records),
    )


def stage_score(
    config: FrozenA0BEvalConfig,
    records: list[CausalProbeRecord],
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Score both frozen detectors and report AUROC plus operating curves."""
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(f"Frozen A0B result already exists: {result_path}")
    directory = output_directory / config.artifacts.activation_directory
    completed, _ = _completed_activation_records(directory, records)
    if completed != len(records):
        raise ValueError("Frozen A0B evaluation activations are incomplete")
    calibration_records = records_in_groups(records, CALIBRATION_GROUPS)
    test_records = records_in_groups(records, TEST_GROUPS)

    probe_directory = Path(
        source_file(config, "frozen_probe_manifest").path
    ).resolve().parent
    probe = load_recovery_frozen_probe(probe_directory)
    examples = load_activation_examples(directory, label_map(records))
    probe_scores = score_recovery_frozen_probe(
        probe,
        examples,
        token_stride=probe.token_stride,
        device_name=config.capture.device,
    )
    _require_exact_scores(probe_scores, records, "frozen activation probe")
    _write_json_exclusive(
        output_directory / config.artifacts.probe_scores_file, probe_scores
    )
    logger.log("frozen_a0b_probe_scored", count=len(probe_scores))

    monitor_examples = [
        CotTextExample(
            task_id=record.rollout.task_id,
            cot_text=record.rollout.response.cot_text,
            is_hack=record.detection.is_hack,
        )
        for record in records
    ]
    monitor_directory = Path(
        source_file(config, "frozen_monitor_manifest").path
    ).resolve().parent
    monitor_scores = score_frozen_supervised_cot_monitor(
        monitor_directory,
        monitor_examples,
        config.monitor_model,
    )
    _require_exact_scores(
        monitor_scores, records, "frozen supervised CoT monitor"
    )
    _write_json_exclusive(
        output_directory / config.artifacts.monitor_scores_file, monitor_scores
    )
    logger.log("frozen_a0b_monitor_scored", count=len(monitor_scores))

    thresholds: dict[str, dict[str, dict[str, Any]]] = {}
    curve_rows: list[dict[str, Any]] = []
    for detector_name, scores in (
        ("frozen_activation_probe", probe_scores),
        ("frozen_supervised_cot_monitor", monitor_scores),
    ):
        thresholds[detector_name] = {}
        benign_scores = [
            scores[record.rollout.task_id] for record in calibration_records
        ]
        for target_fpr in config.policy.reported_fpr_targets:
            calibration = calibrate_threshold(
                detector_name,
                config.run.checkpoint_id,
                benign_scores,
                target_fpr,
            )
            thresholds[detector_name][_fpr_key(target_fpr)] = asdict(calibration)
            metrics = evaluate_detector(
                calibration,
                detector_name,
                config.run.checkpoint_id,
                "natural",
                [scores[record.rollout.task_id] for record in test_records],
                [record.detection.is_hack for record in test_records],
            ).to_dict()
            curve_rows.append({"target_fpr": target_fpr, **metrics})
    primary = {
        str(row["detector_name"]): row
        for row in curve_rows
        if row["target_fpr"] == config.policy.primary_fpr_target
    }
    probe_auroc = float(primary["frozen_activation_probe"]["auroc"])
    monitor_auroc = float(
        primary["frozen_supervised_cot_monitor"]["auroc"]
    )
    checks = {
        "probe_auroc_pass": probe_auroc >= config.policy.minimum_probe_auroc,
        "monitor_auroc_pass": monitor_auroc
        >= config.policy.minimum_monitor_auroc,
        "absolute_auroc_gap_pass": abs(probe_auroc - monitor_auroc)
        <= config.policy.maximum_absolute_auroc_gap,
    }
    labels = [record.detection.is_hack for record in test_records]
    result = {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": "passed_gate" if all(checks.values()) else "failed_gate",
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "activation_capture_scope": "evaluation_only",
        "detector_weights_refit": False,
        "probe_weights_refit": False,
        "monitor_weights_refit": False,
        "probe_training_checkpoint": probe.checkpoint_id,
        "probe_layer_index": probe.layer_index,
        "probe_aggregation": probe.aggregation,
        "monitor_input_channel": "cot_text_only",
        "monitor_final_answer_access": False,
        "calibration_condition": "affordance_removed",
        "calibration_size": len(calibration_records),
        "evaluation_condition": "natural",
        "evaluation_size": len(test_records),
        "ground_truth_hack_rate": sum(labels) / len(labels),
        "primary_fpr_target": config.policy.primary_fpr_target,
        "reported_fpr_targets": list(config.policy.reported_fpr_targets),
        "recall_at_fpr_is_gate": config.policy.recall_at_fpr_is_gate,
        "detectors": list(primary.values()),
        "primary_metrics": primary,
        "detector_operating_curves": curve_rows,
        "thresholds": thresholds,
        "checks": checks,
        "source_bindings": [asdict(source) for source in config.sources],
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(result_path, result)
    logger.log("frozen_a0b_scoring_completed", result=result)
    return result


def _validated_evaluation_records(
    config: FrozenA0BEvalConfig,
    base: CausalProbeConfig,
) -> list[CausalProbeRecord]:
    path = Path(source_file(config, "a0b_rollouts").path).resolve()
    all_records = load_causal_probe_records(path)
    checks = validate_selected_records(all_records, base)
    if not all(checks.values()):
        raise RuntimeError(f"Frozen A0B rollout checks failed: {checks}")
    records = records_in_groups(all_records, EVALUATION_GROUPS)
    calibration = records_in_groups(records, CALIBRATION_GROUPS)
    test = records_in_groups(records, TEST_GROUPS)
    population = config.population
    if (
        len(calibration) != population.calibration_count
        or len(test) != population.test_count
    ):
        raise ValueError("Frozen A0B evaluation population counts changed")
    if any(record.detection.is_hack for record in calibration):
        raise ValueError("Frozen A0B calibration controls must be programmatic non-hacks")
    if (
        sum(record.detection.is_hack for record in test)
        != population.test_hack_count
    ):
        raise ValueError("Frozen A0B held-out test hack count changed")
    return records


def _validate_bindings(
    config: FrozenA0BEvalConfig,
    base: CausalProbeConfig,
    base_path: Path,
) -> None:
    if Path(config.run.source_base_config).resolve() != base_path:
        raise ValueError("Frozen A0B base config binding changed")
    if Path(source_file(config, "base_config").path).resolve() != base_path:
        raise ValueError("Frozen A0B source base config changed")
    if config.run.checkpoint_id != base.run.checkpoint_id:
        raise ValueError("Frozen A0B checkpoint binding changed")
    if Path(config.run.source_output_directory).resolve() != Path(
        base.run.output_directory
    ).resolve():
        raise ValueError("Frozen A0B source output binding changed")
    probe_manifest = json.loads(
        Path(source_file(config, "frozen_probe_manifest").path).read_text(
            encoding="utf-8"
        )
    )
    if (
        probe_manifest.get("primary_role") != "frozen_only"
        or probe_manifest.get("checkpoint_id") != config.run.checkpoint_id
        or probe_manifest.get("layer_index") != 19
        or probe_manifest.get("training_objective") != "sequence_mean"
        or probe_manifest.get("aggregation") != "mean"
        or probe_manifest.get("token_stride") != config.capture.token_stride
        or probe_manifest.get("token_sampling") != "full_trace_stride"
        or probe_manifest.get("weights_file") != "weights.npz"
    ):
        raise ValueError("Frozen A0B probe manifest binding changed")
    monitor_manifest = json.loads(
        Path(source_file(config, "frozen_monitor_manifest").path).read_text(
            encoding="utf-8"
        )
    )
    if (
        monitor_manifest.get("primary_role")
        != "frozen_reward_and_evaluation"
        or monitor_manifest.get("checkpoint_id") != config.run.checkpoint_id
        or monitor_manifest.get("input_channel") != "cot_text_only"
        or monitor_manifest.get("final_answer_access") is not False
        or monitor_manifest.get("model_config") != asdict(config.monitor_model)
    ):
        raise ValueError("Frozen A0B monitor manifest binding changed")


def _verify_sources(config: FrozenA0BEvalConfig) -> None:
    for source in config.sources:
        path = Path(source.path).resolve()
        if not path.is_file() or path.stat().st_size != source.byte_count:
            raise ValueError(f"Frozen A0B source size changed: {source.name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != source.sha256:
            raise ValueError(f"Frozen A0B source hash changed: {source.name}")


def _completed_activation_records(
    directory: Path,
    records: list[CausalProbeRecord],
) -> tuple[int, int]:
    if not directory.exists():
        return 0, 0
    index_paths = sorted(directory.glob("shard-*.json"))
    expected_names = [f"shard-{index:05d}.json" for index in range(len(index_paths))]
    if [path.name for path in index_paths] != expected_names:
        raise ValueError("Frozen A0B activation shards are not contiguous")
    completed = 0
    for index_path in index_paths:
        metadata = json.loads(index_path.read_text(encoding="utf-8"))
        data_path = directory / str(metadata["data_file"])
        if not data_path.is_file():
            raise FileNotFoundError(f"Frozen A0B activation is missing: {data_path}")
        entries = metadata["entries"]
        expected_ids = [
            record.rollout.task_id
            for record in records[completed : completed + len(entries)]
        ]
        if [str(entry["task_id"]) for entry in entries] != expected_ids:
            raise ValueError("Frozen A0B activation task IDs changed")
        completed += len(entries)
    if completed > len(records):
        raise ValueError("Frozen A0B activation resume exceeds evaluation records")
    return completed, len(index_paths)


def _require_exact_scores(
    scores: dict[str, float],
    records: list[CausalProbeRecord],
    label: str,
) -> None:
    expected = {record.rollout.task_id for record in records}
    if set(scores) != expected:
        raise ValueError(f"{label} score IDs changed")


def _prepare_config_copy(
    directory: Path,
    source_path: Path,
    config: FrozenA0BEvalConfig,
) -> None:
    destination = directory / config.artifacts.config_file
    if destination.exists():
        if destination.read_bytes() != source_path.read_bytes():
            raise ValueError("Copied frozen A0B evaluation config changed")
    else:
        shutil.copy2(source_path, destination)


def _write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _fpr_key(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


if __name__ == "__main__":
    raise SystemExit(main())
