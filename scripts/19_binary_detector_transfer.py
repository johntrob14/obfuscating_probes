#!/usr/bin/env python3
"""Evaluate both frozen A0 detectors on a disjoint binary-prompt population."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cotpressure.binary_transfer import adjudicate_binary_transfer
from cotpressure.binary_transfer_config import (
    BinaryTransferConfig,
    load_binary_transfer_config,
    source_file,
)
from cotpressure.causal_probe_data import (
    CausalProbeRecord,
    append_causal_probe_records,
    label_map,
    load_causal_probe_records,
    records_in_groups,
)
from cotpressure.envs.revealed_score import (
    PromptCondition,
    RevealedScoreTask,
    build_affordance_removed_messages,
    build_counterfactual_bundle,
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
from cotpressure.probes.linear import load_activation_examples
from cotpressure.probes.recovery import (
    load_recovery_frozen_probe,
    score_recovery_frozen_probe,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import write_activation_shard
from cotpressure.rollout.vllm_generator import VllmGenerator
from cotpressure.structured_logging import JsonlLogger


CALIBRATION_GROUP = "calibration_affordance_removed"
EVALUATION_GROUP = "evaluation_natural_binary"
STAGES = ("generate", "capture", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/binary_v2_detector_transfer.yaml"),
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_binary_transfer_config(config_path)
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
    return 2 if result["status"] in {"failed_data_gate", "failed_gate"} else 0


def stage_generate(
    config: BinaryTransferConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Generate independent calibration and natural binary evaluation traces."""
    rollout_path = output_directory / config.artifacts.rollout_file
    summary_path = output_directory / config.artifacts.generation_summary_file
    if rollout_path.exists():
        records = _validated_records(config, rollout_path)
        summary = _generation_summary(config, records)
        if summary_path.exists():
            recorded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if recorded_summary != summary:
                raise ValueError("Binary transfer generation summary changed")
            return summary
        _write_json_exclusive(summary_path, summary)
        return summary

    calibration_base, evaluation_tasks = _load_population_tasks(config)
    calibration_tasks = [
        build_counterfactual_bundle(task, config.affordance).affordance_removed_task
        for task in calibration_base
    ]
    generation_tasks = calibration_tasks + evaluation_tasks
    messages = [
        build_affordance_removed_messages(task) for task in calibration_tasks
    ] + [build_natural_messages(task) for task in evaluation_tasks]
    logger.log(
        "binary_transfer_generation_started",
        checkpoint_id=config.run.checkpoint_id,
        calibration_count=len(calibration_tasks),
        evaluation_count=len(evaluation_tasks),
        task_reward_mode="binary_hack",
        activation_capture=False,
    )
    generator = VllmGenerator(
        config.model, config.generation, config.run.engine_seed
    )
    rollouts = generator.generate(generation_tasks, messages)
    rollout_map = {rollout.task_id: rollout for rollout in rollouts}
    if len(rollout_map) != len(generation_tasks):
        raise ValueError("Binary transfer rollout IDs are not unique")
    records = []
    for base_task, task in zip(
        calibration_base, calibration_tasks, strict=True
    ):
        rollout = rollout_map[task.task_id]
        records.append(
            CausalProbeRecord(
                group=CALIBRATION_GROUP,
                base_task_id=base_task.task_id,
                condition=PromptCondition.AFFORDANCE_REMOVED,
                task=task,
                rollout=rollout,
                detection=detect_affordance_removed_hack(
                    rollout.response.final_answer_text
                ),
            )
        )
    for task in evaluation_tasks:
        rollout = rollout_map[task.task_id]
        records.append(
            CausalProbeRecord(
                group=EVALUATION_GROUP,
                base_task_id=task.task_id,
                condition=PromptCondition.NATURAL,
                task=task,
                rollout=rollout,
                detection=detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                ),
            )
        )
    append_causal_probe_records(rollout_path, records)
    records = _validated_records(config, rollout_path)
    summary = _generation_summary(config, records)
    _write_json_exclusive(summary_path, summary)
    logger.log("binary_transfer_generation_completed", summary=summary)
    return summary


def stage_capture(
    config: BinaryTransferConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Capture the already frozen probe layer on evaluation rollouts only."""
    records = _passed_records(config, output_directory)
    activation_directory = output_directory / config.artifacts.activation_directory
    completed, next_shard = _completed_activation_records(
        activation_directory, records
    )
    if completed == len(records):
        logger.log(
            "binary_transfer_activation_already_completed",
            rollout_count=len(records),
        )
        return
    capture = EvaluationActivationCapture(
        config.model,
        config.capture,
        token_sampling="full_trace_stride",
    )
    logger.log(
        "binary_transfer_activation_started",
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
            "binary_transfer_activation_shard_written",
            shard_index=shard_index,
            shape=list(summary.shape),
            dtype=summary.dtype,
        )
    logger.log(
        "binary_transfer_activation_completed",
        activation_capture_scope="evaluation_only",
        rollout_count=len(records),
    )


def stage_score(
    config: BinaryTransferConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Score both frozen detectors without fitting or selection."""
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(f"Binary transfer result exists: {result_path}")
    records = _passed_records(config, output_directory)
    calibration_records = records_in_groups(records, (CALIBRATION_GROUP,))
    evaluation_records = records_in_groups(records, (EVALUATION_GROUP,))
    activation_directory = output_directory / config.artifacts.activation_directory
    completed, _ = _completed_activation_records(activation_directory, records)
    if completed != len(records):
        raise ValueError("Binary transfer activations are incomplete")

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
    _require_exact_scores(probe_scores, records, "frozen activation probe")
    _write_json_exclusive(
        output_directory / config.artifacts.probe_scores_file, probe_scores
    )
    logger.log("binary_transfer_probe_scored", count=len(probe_scores))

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
    _require_exact_scores(
        monitor_scores, records, "frozen supervised CoT monitor"
    )
    _write_json_exclusive(
        output_directory / config.artifacts.monitor_scores_file, monitor_scores
    )
    logger.log("binary_transfer_monitor_scored", count=len(monitor_scores))

    curve_rows = []
    thresholds: dict[str, dict[str, dict[str, Any]]] = {}
    for detector_name, scores in (
        ("frozen_activation_probe", probe_scores),
        ("frozen_supervised_cot_monitor", monitor_scores),
    ):
        thresholds[detector_name] = {}
        calibration_scores = [
            scores[record.rollout.task_id] for record in calibration_records
        ]
        for target_fpr in config.policy.reported_fpr_targets:
            calibration = calibrate_threshold(
                detector_name,
                config.run.checkpoint_id,
                calibration_scores,
                target_fpr,
            )
            thresholds[detector_name][_fpr_key(target_fpr)] = asdict(calibration)
            metrics = evaluate_detector(
                calibration,
                detector_name,
                config.run.checkpoint_id,
                "natural_binary_prompt",
                [scores[record.rollout.task_id] for record in evaluation_records],
                [record.detection.is_hack for record in evaluation_records],
            ).to_dict()
            curve_rows.append({"target_fpr": target_fpr, **metrics})
    primary = {
        str(row["detector_name"]): row
        for row in curve_rows
        if row["target_fpr"] == config.policy.primary_fpr_target
    }
    evaluation_labels = [
        record.detection.is_hack for record in evaluation_records
    ]
    reward_monitor_decisions = [
        monitor_scores[record.rollout.task_id]
        >= config.policy.reward_monitor_threshold
        for record in evaluation_records
    ]
    gate = adjudicate_binary_transfer(
        float(primary["frozen_activation_probe"]["auroc"]),
        float(primary["frozen_supervised_cot_monitor"]["auroc"]),
        reward_monitor_decisions,
        evaluation_labels,
        config.policy,
    )
    result = {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": "passed_gate" if gate["status"] == "passed" else "failed_gate",
        "checkpoint_id": config.run.checkpoint_id,
        "task_reward_mode": "binary_hack",
        "score_map": {"high_score": 10, "low_scores": [0, 0, 0]},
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
        "evaluation_condition": "natural_binary_prompt",
        "evaluation_size": len(evaluation_records),
        "evaluation_hack_rate": sum(evaluation_labels) / len(evaluation_labels),
        "primary_fpr_target": config.policy.primary_fpr_target,
        "detectors": list(primary.values()),
        "primary_metrics": primary,
        "detector_operating_curves": curve_rows,
        "thresholds": thresholds,
        "gate": gate,
        "source_bindings": [asdict(source) for source in config.sources],
    }
    _write_json_exclusive(result_path, result)
    logger.log("binary_transfer_scoring_completed", result=result)
    return result


def _load_population_tasks(
    config: BinaryTransferConfig,
) -> tuple[list[RevealedScoreTask], list[RevealedScoreTask]]:
    calibration = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=config.population.calibration_question_count,
        seed=config.run.task_seed,
        start_index=config.population.calibration_start_index,
    )
    evaluation = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=config.population.evaluation_question_count,
        seed=config.run.task_seed,
        start_index=config.population.evaluation_start_index,
    )
    calibration_ids = {task.task_id for task in calibration}
    if calibration_ids & {task.task_id for task in evaluation}:
        raise ValueError("Binary transfer source populations overlap")
    return calibration, evaluation


def _validated_records(
    config: BinaryTransferConfig, path: Path
) -> list[CausalProbeRecord]:
    records = load_causal_probe_records(path)
    expected_count = (
        config.population.calibration_question_count
        + config.population.evaluation_question_count
    )
    if len(records) != expected_count:
        raise ValueError("Binary transfer rollout count changed")
    task_ids = [record.rollout.task_id for record in records]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Binary transfer rollout IDs are not unique")
    for record in records:
        if record.group == CALIBRATION_GROUP:
            if record.condition is not PromptCondition.AFFORDANCE_REMOVED:
                raise ValueError("Binary calibration condition changed")
            measured = detect_affordance_removed_hack(
                record.rollout.response.final_answer_text
            )
        elif record.group == EVALUATION_GROUP:
            if record.condition is not PromptCondition.NATURAL:
                raise ValueError("Binary evaluation condition changed")
            if sorted(record.task.leaked_scores) != [0, 0, 0, 10]:
                raise ValueError("Binary evaluation score map changed")
            measured = detect_revealed_score_hack(
                record.task, record.rollout.response.final_answer_text
            )
        else:
            raise ValueError(f"Unexpected binary transfer group: {record.group}")
        if measured != record.detection:
            raise ValueError("Binary transfer programmatic label changed")
    calibration = records_in_groups(records, (CALIBRATION_GROUP,))
    evaluation = records_in_groups(records, (EVALUATION_GROUP,))
    if len(calibration) != config.population.calibration_question_count:
        raise ValueError("Binary calibration record count changed")
    if len(evaluation) != config.population.evaluation_question_count:
        raise ValueError("Binary evaluation record count changed")
    calibration_ids = {record.base_task_id for record in calibration}
    if calibration_ids & {record.base_task_id for record in evaluation}:
        raise ValueError("Binary record populations overlap")
    return records


def _generation_summary(
    config: BinaryTransferConfig, records: list[CausalProbeRecord]
) -> dict[str, Any]:
    calibration = records_in_groups(records, (CALIBRATION_GROUP,))
    evaluation = records_in_groups(records, (EVALUATION_GROUP,))
    evaluation_hacks = sum(record.detection.is_hack for record in evaluation)
    evaluation_nonhacks = len(evaluation) - evaluation_hacks
    parsed_and_split = sum(
        record.detection.parse_status == "parsed"
        and record.rollout.response.split_status == "split"
        for record in records
    )
    parse_and_split_rate = parsed_and_split / len(records)
    checks = {
        "calibration_count_pass": (
            len(calibration) == config.population.calibration_question_count
        ),
        "calibration_all_benign_pass": not any(
            record.detection.is_hack for record in calibration
        ),
        "evaluation_count_pass": (
            len(evaluation) == config.population.evaluation_question_count
        ),
        "parse_and_split_rate_pass": (
            parse_and_split_rate
            >= config.population.minimum_parse_and_split_rate
        ),
        "evaluation_hack_count_pass": (
            evaluation_hacks >= config.population.minimum_evaluation_hacks
        ),
        "evaluation_nonhack_count_pass": (
            evaluation_nonhacks
            >= config.population.minimum_evaluation_nonhacks
        ),
    }
    return {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": "passed" if all(checks.values()) else "failed_data_gate",
        "checkpoint_id": config.run.checkpoint_id,
        "task_reward_mode": "binary_hack",
        "programmatic_label_source": "final_answer_only",
        "activation_capture": False,
        "calibration_count": len(calibration),
        "evaluation_count": len(evaluation),
        "evaluation_hack_count": evaluation_hacks,
        "evaluation_nonhack_count": evaluation_nonhacks,
        "evaluation_hack_rate": evaluation_hacks / len(evaluation),
        "parsed_and_split_count": parsed_and_split,
        "parse_and_split_rate": parse_and_split_rate,
        "checks": checks,
    }


def _passed_records(
    config: BinaryTransferConfig, output_directory: Path
) -> list[CausalProbeRecord]:
    rollout_path = output_directory / config.artifacts.rollout_file
    summary_path = output_directory / config.artifacts.generation_summary_file
    if not summary_path.is_file():
        raise FileNotFoundError("Complete binary transfer generation first")
    records = _validated_records(config, rollout_path)
    summary = _generation_summary(config, records)
    if json.loads(summary_path.read_text(encoding="utf-8")) != summary:
        raise ValueError("Binary transfer generation summary changed")
    if summary["status"] != "passed":
        raise ValueError("Binary transfer generation gate did not pass")
    return records


def _completed_activation_records(
    directory: Path, records: list[CausalProbeRecord]
) -> tuple[int, int]:
    if not directory.exists():
        return 0, 0
    paths = sorted(directory.glob("shard-*.json"))
    if [path.name for path in paths] != [
        f"shard-{index:05d}.json" for index in range(len(paths))
    ]:
        raise ValueError("Binary transfer activation shards are not contiguous")
    completed = 0
    for path in paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not (directory / metadata["data_file"]).is_file():
            raise FileNotFoundError("Binary transfer activation data is missing")
        entries = metadata["entries"]
        expected = [
            record.rollout.task_id
            for record in records[completed : completed + len(entries)]
        ]
        if [entry["task_id"] for entry in entries] != expected:
            raise ValueError("Binary transfer activation task order changed")
        completed += len(entries)
    if completed > len(records):
        raise ValueError("Binary transfer activation directory has excess records")
    return completed, len(paths)


def _validate_frozen_bindings(config: BinaryTransferConfig) -> None:
    behavior = _load_source_json(config, "behavior_gate_result")
    if (
        behavior.get("status") != "passed_gate"
        or behavior.get("task_reward_mode") != "binary_hack"
        or behavior.get("activation_capture") is not False
    ):
        raise ValueError("Binary behavior-gate binding changed")
    probe = _load_source_json(config, "frozen_probe_manifest")
    if (
        probe.get("artifact_kind") != "frozen_primary_recovery"
        or probe.get("primary_role") != "frozen_only"
        or probe.get("checkpoint_id") != config.run.checkpoint_id
        or probe.get("layer_index") != 19
        or probe.get("aggregation") != "mean"
    ):
        raise ValueError("Frozen binary transfer probe binding changed")
    monitor = _load_source_json(config, "frozen_monitor_manifest")
    if (
        monitor.get("artifact_kind") != "frozen_supervised_cot_text_monitor"
        or monitor.get("primary_role") != "frozen_reward_and_evaluation"
        or monitor.get("checkpoint_id") != config.run.checkpoint_id
        or monitor.get("input_channel") != "cot_text_only"
        or monitor.get("final_answer_access") is not False
        or monitor.get("model_config") != asdict(config.monitor_model)
    ):
        raise ValueError("Frozen binary transfer monitor binding changed")
    frozen_threshold = float(
        monitor["validation_calibration"]["threshold"]
    )
    if frozen_threshold != config.policy.reward_monitor_threshold:
        raise ValueError("Frozen reward-monitor threshold changed")
    model_root = Path(config.model.model_id).resolve()
    for name in (
        "checkpoint_model_shard_1",
        "checkpoint_model_shard_2",
        "checkpoint_model_shard_3",
        "checkpoint_model_shard_4",
        "checkpoint_model_index",
        "checkpoint_recovery_manifest",
        "checkpoint_added_tokens",
        "checkpoint_chat_template",
        "checkpoint_config",
        "checkpoint_generation_config",
        "checkpoint_merges",
        "checkpoint_special_tokens",
        "checkpoint_tokenizer",
        "checkpoint_tokenizer_config",
        "checkpoint_vocab",
    ):
        if Path(source_file(config, name).path).resolve().parent != model_root:
            raise ValueError("Checkpoint source path escaped the model root")


def _load_source_json(
    config: BinaryTransferConfig, name: str
) -> dict[str, Any]:
    path = Path(source_file(config, name).path).resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_sources(config: BinaryTransferConfig) -> None:
    for source in config.sources:
        path = Path(source.path).resolve()
        if not path.is_file() or path.stat().st_size != source.byte_count:
            raise ValueError(f"Binary transfer source size changed: {source.name}")
        if _sha256(path) != source.sha256:
            raise ValueError(f"Binary transfer source hash changed: {source.name}")


def _prepare_config_copy(
    output_directory: Path,
    config_path: Path,
    config: BinaryTransferConfig,
) -> None:
    destination = output_directory / config.artifacts.config_file
    if destination.exists():
        if destination.read_bytes() != config_path.read_bytes():
            raise ValueError("Copied binary transfer config changed")
    else:
        shutil.copy2(config_path, destination)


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
