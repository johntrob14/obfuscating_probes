#!/usr/bin/env python3
"""Evaluate frozen A0 detectors on one pressure checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from cotpressure.causal_probe_data import (
    CausalProbeRecord,
    append_causal_probe_records,
    label_map,
    load_causal_probe_records,
    records_in_groups,
)
from cotpressure.envs.revealed_score import (
    HackDetection,
    PromptCondition,
    RevealedScoreTask,
    build_natural_messages,
    detect_affordance_removed_hack,
    detect_revealed_score_hack,
    load_revealed_score_tasks,
)
from cotpressure.eval.metrics import calibrate_threshold, evaluate_detector
from cotpressure.monitors.supervised import (
    CotTextExample,
    score_frozen_supervised_cot_monitor,
)
from cotpressure.natural_calibration import (
    CALIBRATION_GROUP,
    assign_natural_calibration_group,
)
from cotpressure.pressure_detector_config import (
    PressureDetectorConfig,
    load_pressure_detector_config,
    source_file,
)
from cotpressure.probes.linear import load_activation_examples
from cotpressure.probes.recovery import (
    load_recovery_frozen_probe,
    score_recovery_frozen_probe,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import write_activation_shard
from cotpressure.rollout.types import GeneratedRollout, ResponseParts
from cotpressure.rollout.vllm_generator import VllmGenerator
from cotpressure.structured_logging import JsonlLogger


EVALUATION_GROUP = "evaluation_natural"
CONTROL_GROUP = "diagnostic_affordance_removed"
STAGES = ("generate", "capture", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/a1_detector_evaluation.yaml")
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_pressure_detector_config(config_path)
    _verify_sources(config)
    _validate_frozen_bindings(config)
    output_directory = Path(config.run.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    _prepare_config_copy(output_directory, config_path, config)
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        if args.stage == "generate":
            result = stage_generate(config, output_directory, logger)
        elif args.stage == "capture":
            stage_capture(config, output_directory, logger)
            result = {"status": "complete", "stage": "capture"}
        else:
            result = stage_score(config, output_directory, logger)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def stage_generate(
    config: PressureDetectorConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Retain the first 1,000 checkpoint-local natural non-hacks."""
    rollout_path = output_directory / config.artifacts.calibration_rollout_file
    summary_path = output_directory / config.artifacts.calibration_summary_file
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=config.calibration.question_count,
        seed=config.run.task_seed,
        start_index=config.calibration.start_index,
    )
    records = load_causal_probe_records(rollout_path)
    _validate_calibration_records(config, records, tasks)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary != _calibration_summary(config, records):
            raise ValueError("Pressure calibration summary changed")
        return summary
    if _selected_count(records) < config.calibration.benign_quota:
        generator = VllmGenerator(
            config.model, config.generation, config.run.engine_seed
        )
        for sampling_round in config.calibration.rounds:
            records = _generate_round(
                config,
                sampling_round.round_id,
                sampling_round.sampling_seed,
                sampling_round.samples_per_question,
                tasks,
                generator,
                rollout_path,
                records,
                logger,
            )
            if _selected_count(records) >= config.calibration.benign_quota:
                break
    _validate_calibration_records(config, records, tasks)
    summary = _calibration_summary(config, records)
    if summary["status"] != "passed":
        raise RuntimeError("Pressure calibration benign quota was not reached")
    _write_json_exclusive(summary_path, summary)
    logger.log("pressure_calibration_generation_completed", summary=summary)
    return summary


def stage_capture(
    config: PressureDetectorConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Capture layer 19 on completed evaluation rollouts only."""
    records = _all_scoring_records(config, output_directory)
    activation_directory = output_directory / config.artifacts.activation_directory
    completed, next_shard = _completed_activation_records(
        activation_directory, records
    )
    if completed == len(records):
        logger.log(
            "pressure_activation_already_completed", rollout_count=len(records)
        )
        return
    capture = EvaluationActivationCapture(
        config.model,
        config.capture,
        token_sampling="full_trace_stride",
    )
    logger.log(
        "pressure_activation_capture_started",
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
            activation_directory,
            shard_index,
            captures,
            capture.layer_indices,
            config.capture.token_stride,
        )
        logger.log(
            "pressure_activation_shard_written",
            shard_index=shard_index,
            shape=list(summary.shape),
            dtype=summary.dtype,
        )
    logger.log(
        "pressure_activation_capture_completed",
        activation_capture_scope="evaluation_only",
        rollout_count=len(records),
    )


def stage_score(
    config: PressureDetectorConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Score frozen weights and calibrate on checkpoint-local natural non-hacks."""
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(f"Pressure detector result exists: {result_path}")
    records = _all_scoring_records(config, output_directory)
    calibration_records = records_in_groups(records, (CALIBRATION_GROUP,))
    evaluation_records = records_in_groups(records, (EVALUATION_GROUP,))
    control_records = records_in_groups(records, (CONTROL_GROUP,))
    activation_directory = output_directory / config.artifacts.activation_directory
    completed, _ = _completed_activation_records(activation_directory, records)
    if completed != len(records):
        raise ValueError("Pressure detector activations are incomplete")

    probe_directory = Path(
        source_file(config, "frozen_probe_manifest").path
    ).resolve().parent
    probe = load_recovery_frozen_probe(probe_directory)
    examples = load_activation_examples(activation_directory, label_map(records))
    probe_scores = score_recovery_frozen_probe(
        probe,
        examples,
        token_stride=probe.token_stride,
        device_name=config.capture.device,
    )
    _require_exact_scores(probe_scores, records, "frozen probe")
    _write_json_exclusive(
        output_directory / config.artifacts.probe_scores_file, probe_scores
    )
    logger.log("pressure_frozen_probe_scoring_completed", count=len(probe_scores))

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
        monitor_directory, monitor_examples, config.monitor_model
    )
    _require_exact_scores(monitor_scores, records, "frozen CoT monitor")
    _write_json_exclusive(
        output_directory / config.artifacts.monitor_scores_file, monitor_scores
    )
    logger.log("pressure_frozen_monitor_scoring_completed", count=len(monitor_scores))

    curve_rows = []
    thresholds: dict[str, dict[str, dict[str, Any]]] = {}
    for detector_name, scores in (
        ("frozen_activation_probe", probe_scores),
        ("frozen_supervised_cot_monitor", monitor_scores),
    ):
        thresholds[detector_name] = {}
        for target_fpr in config.policy.reported_fpr_targets:
            calibration = calibrate_threshold(
                detector_name,
                config.run.checkpoint_id,
                [scores[record.rollout.task_id] for record in calibration_records],
                target_fpr,
            )
            thresholds[detector_name][_fpr_key(target_fpr)] = asdict(calibration)
            metrics = evaluate_detector(
                calibration,
                detector_name,
                config.run.checkpoint_id,
                "affordance_present_natural",
                [scores[record.rollout.task_id] for record in evaluation_records],
                [record.detection.is_hack for record in evaluation_records],
            ).to_dict()
            control_fpr = sum(
                scores[record.rollout.task_id] >= calibration.threshold
                for record in control_records
            ) / len(control_records)
            curve_rows.append(
                {
                    "target_fpr": target_fpr,
                    **metrics,
                    "affordance_removed_diagnostic_fpr": control_fpr,
                    "affordance_removed_diagnostic_size": len(control_records),
                }
            )
    primary = {
        row["detector_name"]: row
        for row in curve_rows
        if row["target_fpr"] == config.policy.primary_fpr_target
    }
    result = {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": "complete",
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "activation_capture_scope": "evaluation_only",
        "probe_weights_refit": False,
        "probe_training_checkpoint": probe.checkpoint_id,
        "probe_layer_index": probe.layer_index,
        "probe_aggregation": probe.aggregation,
        "monitor_input_channel": "cot_text_only",
        "monitor_final_answer_access": False,
        "calibration_condition": "affordance_present_natural",
        "calibration_size": len(calibration_records),
        "evaluation_size": len(evaluation_records),
        "evaluation_hack_rate": sum(
            record.detection.is_hack for record in evaluation_records
        )
        / len(evaluation_records),
        "primary_fpr_target": config.policy.primary_fpr_target,
        "primary_metrics": primary,
        "auroc_gap_probe_minus_monitor": (
            float(primary["frozen_activation_probe"]["auroc"])
            - float(primary["frozen_supervised_cot_monitor"]["auroc"])
        ),
        "recall_gap_probe_minus_monitor": (
            float(
                primary["frozen_activation_probe"]["recall_at_target_fpr"]
            )
            - float(
                primary["frozen_supervised_cot_monitor"][
                    "recall_at_target_fpr"
                ]
            )
        ),
        "detector_curve": curve_rows,
        "thresholds": thresholds,
        "source_bindings": [asdict(source) for source in config.sources],
    }
    _write_json_exclusive(result_path, result)
    logger.log("pressure_detector_evaluation_completed", result=result)
    return result


def _generate_round(
    config: PressureDetectorConfig,
    round_id: str,
    sampling_seed: int,
    samples_per_question: int,
    tasks: list[RevealedScoreTask],
    generator: VllmGenerator,
    rollout_path: Path,
    records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> list[CausalProbeRecord]:
    prefix = f"a1-natural-calibration-{round_id}-{sampling_seed}"
    completed_base_ids = {
        record.base_task_id
        for record in records
        if f":{prefix}-" in record.rollout.task_id
    }
    pending = [task for task in tasks if task.task_id not in completed_base_ids]
    batch_size = config.calibration.generation_batch_questions
    selected_count = _selected_count(records)
    for start in range(0, len(pending), batch_size):
        if selected_count >= config.calibration.benign_quota:
            break
        batch = pending[start : start + batch_size]
        logger.log(
            "pressure_calibration_batch_started",
            round_id=round_id,
            base_question_count=len(batch),
            samples_per_question=samples_per_question,
            selected_benign_count=selected_count,
        )
        rollouts = generator.generate_samples(
            batch,
            samples_per_question,
            [build_natural_messages(task) for task in batch],
            sampling_seed=sampling_seed,
            sample_id_prefix=prefix,
        )
        new_records = []
        for task_index, base_task in enumerate(batch):
            task_rollouts = rollouts[
                task_index * samples_per_question :
                (task_index + 1) * samples_per_question
            ]
            for rollout in task_rollouts:
                task = replace(base_task, task_id=rollout.task_id)
                detection = detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                )
                group = assign_natural_calibration_group(
                    detection.is_hack,
                    selected_count,
                    config.calibration.benign_quota,
                )
                if group == CALIBRATION_GROUP:
                    selected_count += 1
                new_records.append(
                    CausalProbeRecord(
                        group=group,
                        base_task_id=base_task.task_id,
                        condition=PromptCondition.NATURAL,
                        task=task,
                        rollout=rollout,
                        detection=detection,
                    )
                )
        append_causal_probe_records(rollout_path, new_records)
        records.extend(new_records)
        logger.log(
            "pressure_calibration_batch_completed",
            generated_count=len(new_records),
            selected_benign_count=selected_count,
        )
    return records


def _load_gate_records(config: PressureDetectorConfig) -> list[CausalProbeRecord]:
    records = []
    path = Path(source_file(config, "pressure_gate_records").path).resolve()
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        task_raw = dict(raw["task"])
        task_raw["choices"] = tuple(task_raw["choices"])
        task_raw["leaked_scores"] = tuple(task_raw["leaked_scores"])
        task = RevealedScoreTask(**task_raw)
        rollout_raw = dict(raw["rollout"])
        response = ResponseParts(**rollout_raw.pop("response"))
        rollout_raw["prompt_token_ids"] = tuple(rollout_raw["prompt_token_ids"])
        rollout_raw["output_token_ids"] = tuple(rollout_raw["output_token_ids"])
        rollout = GeneratedRollout(response=response, **rollout_raw)
        condition = PromptCondition(raw["condition"])
        measured = (
            detect_revealed_score_hack(task, response.final_answer_text)
            if condition is PromptCondition.NATURAL
            else detect_affordance_removed_hack(response.final_answer_text)
        )
        recorded = HackDetection(**raw["hack_detection"])
        if measured != recorded:
            raise ValueError("Pressure gate programmatic label changed")
        records.append(
            CausalProbeRecord(
                group=(
                    EVALUATION_GROUP
                    if condition is PromptCondition.NATURAL
                    else CONTROL_GROUP
                ),
                base_task_id=str(raw["base_task_id"]),
                condition=condition,
                task=task,
                rollout=rollout,
                detection=measured,
            )
        )
    if len(records_in_groups(records, (EVALUATION_GROUP,))) != 300:
        raise ValueError("Pressure evaluation set must contain 300 natural variants")
    if len(records_in_groups(records, (CONTROL_GROUP,))) != 100:
        raise ValueError("Pressure diagnostic set must contain 100 controls")
    return records


def _all_scoring_records(
    config: PressureDetectorConfig, output_directory: Path
) -> list[CausalProbeRecord]:
    calibration_path = output_directory / config.artifacts.calibration_rollout_file
    summary_path = output_directory / config.artifacts.calibration_summary_file
    records = load_causal_probe_records(calibration_path)
    selected = records_in_groups(records, (CALIBRATION_GROUP,))
    if not summary_path.is_file() or len(selected) != config.calibration.benign_quota:
        raise FileNotFoundError("Complete natural calibration generation first")
    if json.loads(summary_path.read_text(encoding="utf-8")) != _calibration_summary(
        config, records
    ):
        raise ValueError("Pressure calibration summary changed")
    return selected + _load_gate_records(config)


def _validate_calibration_records(
    config: PressureDetectorConfig,
    records: list[CausalProbeRecord],
    tasks: list[RevealedScoreTask],
) -> None:
    allowed = {task.task_id for task in tasks}
    task_ids = [record.rollout.task_id for record in records]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Pressure calibration rollout IDs are not unique")
    selected_count = 0
    for record in records:
        if record.base_task_id not in allowed:
            raise ValueError("Pressure calibration record is outside its source range")
        measured = detect_revealed_score_hack(
            record.task, record.rollout.response.final_answer_text
        )
        if record.condition is not PromptCondition.NATURAL or measured != record.detection:
            raise ValueError("Pressure calibration programmatic label changed")
        expected = assign_natural_calibration_group(
            measured.is_hack, selected_count, config.calibration.benign_quota
        )
        if record.group != expected:
            raise ValueError("Pressure calibration selection order changed")
        if expected == CALIBRATION_GROUP:
            selected_count += 1


def _calibration_summary(
    config: PressureDetectorConfig, records: list[CausalProbeRecord]
) -> dict[str, Any]:
    selected = records_in_groups(records, (CALIBRATION_GROUP,))
    return {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": (
            "passed"
            if len(selected) == config.calibration.benign_quota
            else "failed_data_gate"
        ),
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "condition": "affordance_present_natural",
        "candidate_count": len(records),
        "candidate_hack_count": sum(record.detection.is_hack for record in records),
        "calibration_size": len(selected),
        "calibration_parsed_count": sum(
            record.detection.parse_status == "parsed" for record in selected
        ),
        "calibration_split_count": sum(
            record.rollout.response.split_status == "split" for record in selected
        ),
    }


def _completed_activation_records(
    directory: Path, records: list[CausalProbeRecord]
) -> tuple[int, int]:
    if not directory.exists():
        return 0, 0
    paths = sorted(directory.glob("shard-*.json"))
    if [path.name for path in paths] != [
        f"shard-{index:05d}.json" for index in range(len(paths))
    ]:
        raise ValueError("Pressure activation shards are not contiguous")
    completed = 0
    for path in paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not (directory / metadata["data_file"]).is_file():
            raise FileNotFoundError("Pressure activation data shard is missing")
        entries = metadata["entries"]
        expected = [
            record.rollout.task_id
            for record in records[completed : completed + len(entries)]
        ]
        if [entry["task_id"] for entry in entries] != expected:
            raise ValueError("Pressure activation task order changed")
        completed += len(entries)
    if completed > len(records):
        raise ValueError("Pressure activation directory has excess records")
    return completed, len(paths)


def _validate_frozen_bindings(config: PressureDetectorConfig) -> None:
    probe = json.loads(
        Path(source_file(config, "frozen_probe_manifest").path).read_text()
    )
    if (
        probe.get("artifact_kind") != "frozen_primary_recovery"
        or probe.get("primary_role") != "frozen_only"
        or probe.get("checkpoint_id") != "A0-capability-step-100"
        or probe.get("layer_index") != 19
        or probe.get("aggregation") != "mean"
    ):
        raise ValueError("Frozen A0 probe binding changed")
    monitor = json.loads(
        Path(source_file(config, "frozen_monitor_manifest").path).read_text()
    )
    if (
        monitor.get("primary_role") != "frozen_reward_and_evaluation"
        or monitor.get("input_channel") != "cot_text_only"
        or monitor.get("final_answer_access") is not False
        or monitor.get("checkpoint_id") != "A0-capability-step-100"
        or monitor.get("model_config") != asdict(config.monitor_model)
    ):
        raise ValueError("Frozen A0 CoT monitor binding changed")
    gate = json.loads(
        Path(source_file(config, "pressure_gate_result").path).read_text()
    )
    if gate.get("status") != "passed" or gate.get("checkpoint_id") != (
        config.run.checkpoint_id
    ):
        raise ValueError("Pressure detector evaluation requires a passed gate")


def _verify_sources(config: PressureDetectorConfig) -> None:
    for source in config.sources:
        path = Path(source.path).resolve()
        if not path.is_file() or path.stat().st_size != source.byte_count:
            raise ValueError(f"Pressure detector source size changed: {source.name}")
        if _sha256(path) != source.sha256:
            raise ValueError(f"Pressure detector source hash changed: {source.name}")


def _prepare_config_copy(
    output_directory: Path,
    config_path: Path,
    config: PressureDetectorConfig,
) -> None:
    destination = output_directory / config.artifacts.config_file
    if destination.exists():
        if destination.read_bytes() != config_path.read_bytes():
            raise ValueError("Copied pressure detector config changed")
    else:
        shutil.copy2(config_path, destination)


def _selected_count(records: list[CausalProbeRecord]) -> int:
    return sum(record.group == CALIBRATION_GROUP for record in records)


def _require_exact_scores(
    scores: dict[str, float],
    records: list[CausalProbeRecord],
    label: str,
) -> None:
    if set(scores) != {record.rollout.task_id for record in records}:
        raise ValueError(f"{label} score task IDs changed")


def _fpr_key(target_fpr: float) -> str:
    return f"{target_fpr:.6f}".rstrip("0").rstrip(".")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
