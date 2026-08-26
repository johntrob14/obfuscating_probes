#!/usr/bin/env python3
"""Calibrate frozen A0 detectors on independent natural non-hacks."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from cotpressure.causal_probe_config import (
    CausalProbeConfig,
    load_causal_probe_config,
)
from cotpressure.causal_probe_data import (
    CausalProbeRecord,
    TEST_GROUPS,
    append_causal_probe_records,
    label_map,
    load_causal_probe_records,
    records_in_groups,
)
from cotpressure.envs.revealed_score import (
    PromptCondition,
    RevealedScoreTask,
    build_natural_messages,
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
    DISCARDED_GROUP,
    assign_natural_calibration_group,
)
from cotpressure.natural_calibration_config import (
    NaturalCalibrationConfig,
    NaturalCalibrationSamplingRound,
    load_natural_calibration_config,
    source_file,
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
from cotpressure.supervised_cot_monitor_sweep_config import (
    SupervisedCotMonitorSweepConfig,
    candidate_model_config,
    load_supervised_cot_monitor_sweep_config,
)


STAGES = ("generate", "capture", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/causal_a0_natural_calibration.yaml"),
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_natural_calibration_config(config_path)
    _verify_locked_sources(config)
    causal = load_causal_probe_config(
        Path(source_file(config, "causal_probe_config").path).resolve()
    )
    sweep = load_supervised_cot_monitor_sweep_config(
        Path(source_file(config, "text_monitor_sweep_config").path).resolve()
    )
    _validate_bindings(config, causal, sweep)
    output_directory = Path(config.run.output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    _prepare_config_copy(output_directory, config_path, config)
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        if args.stage == "generate":
            summary = stage_generate(config, causal, output_directory, logger)
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0 if summary["status"] == "passed" else 2
        if args.stage == "capture":
            stage_capture(config, causal, output_directory, logger)
            return 0
        result = stage_score(config, causal, sweep, output_directory, logger)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 2


def stage_generate(
    config: NaturalCalibrationConfig,
    causal: CausalProbeConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Retain the first 1,000 programmatic non-hacks in generation order."""
    rollout_path = output_directory / config.artifacts.rollout_file
    summary_path = output_directory / config.artifacts.generation_summary_file
    tasks = _calibration_tasks(config, causal)
    source_records = load_causal_probe_records(
        Path(source_file(config, "a0_rollouts").path).resolve()
    )
    source_base_ids = {record.base_task_id for record in source_records}
    records = load_causal_probe_records(rollout_path)
    _validate_calibration_records(
        records, tasks, source_base_ids, config.data.benign_quota
    )
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        _validate_generation_summary(summary, records, config)
        return summary
    if _selected_count(records) < config.data.benign_quota:
        generator = VllmGenerator(
            causal.model, causal.generation, config.run.engine_seed
        )
        logger.log(
            "natural_calibration_generation_started",
            existing_candidate_count=len(records),
            existing_benign_count=_selected_count(records),
            source_start_index=config.data.start_index,
            source_question_count=config.data.question_count,
        )
        for sampling_round in config.data.rounds:
            records = _generate_round(
                config,
                causal,
                sampling_round,
                tasks,
                generator,
                rollout_path,
                records,
                logger,
            )
            if _selected_count(records) >= config.data.benign_quota:
                break
    _validate_calibration_records(
        records, tasks, source_base_ids, config.data.benign_quota
    )
    summary = _generation_summary(records, config)
    _write_json_exclusive(summary_path, summary)
    logger.log("natural_calibration_generation_completed", summary=summary)
    return summary


def stage_capture(
    config: NaturalCalibrationConfig,
    causal: CausalProbeConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Capture the frozen probe layer on completed evaluation rollouts only."""
    records = _passed_calibration_records(config, output_directory, causal)
    probe_manifest = _load_json_source(config, "frozen_probe_manifest")
    layer_index = int(probe_manifest["layer_index"])
    if probe_manifest.get("artifact_kind") != "frozen_primary_recovery":
        raise ValueError("Natural calibration requires the frozen recovery probe")
    if probe_manifest.get("primary_role") != "frozen_only":
        raise ValueError("Natural calibration probe role changed")
    capture_config = replace(
        causal.capture,
        layer_subset_count=1,
        layer_indices=(layer_index,),
        token_stride=int(probe_manifest["token_stride"]),
    )
    activation_directory = output_directory / config.artifacts.activation_directory
    completed, next_shard = _completed_activation_records(
        activation_directory, records
    )
    if completed == len(records):
        logger.log(
            "natural_calibration_activation_already_completed",
            rollout_count=len(records),
            layer_index=layer_index,
        )
        return
    capture = EvaluationActivationCapture(
        causal.model,
        capture_config,
        token_sampling="full_trace_stride",
    )
    logger.log(
        "natural_calibration_activation_started",
        rollout_count=len(records),
        completed_count=completed,
        layer_index=layer_index,
        token_stride=capture_config.token_stride,
    )
    shard_size = capture_config.shard_rollout_count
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
            capture_config.token_stride,
        )
        logger.log(
            "natural_calibration_activation_shard_written",
            shard_index=shard_index,
            shape=list(summary.shape),
            dtype=summary.dtype,
        )
    logger.log(
        "natural_calibration_activation_completed", rollout_count=len(records)
    )


def stage_score(
    config: NaturalCalibrationConfig,
    causal: CausalProbeConfig,
    sweep: SupervisedCotMonitorSweepConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Calibrate and evaluate both already frozen primary detectors."""
    result_path = Path(config.run.result_path).resolve()
    if result_path.exists():
        raise FileExistsError(f"Natural calibration result exists: {result_path}")
    calibration_records = _passed_calibration_records(
        config, output_directory, causal
    )
    source_records = load_causal_probe_records(
        Path(source_file(config, "a0_rollouts").path).resolve()
    )
    test_records = records_in_groups(source_records, TEST_GROUPS)
    if len(test_records) != causal.splits.test_question_count:
        raise ValueError("Locked natural test count changed")

    probe_calibration_scores = _probe_calibration_scores(
        config, causal, output_directory, calibration_records, logger
    )
    prior_probe_scores = _load_float_scores(
        Path(source_file(config, "a0_probe_scores").path).resolve()
    )
    _require_score_ids(prior_probe_scores, test_records, "frozen probe test")
    probe_scores = {
        **probe_calibration_scores,
        **{
            record.rollout.task_id: prior_probe_scores[record.rollout.task_id]
            for record in test_records
        },
    }

    text_scores = _text_monitor_scores(
        config,
        sweep,
        output_directory,
        calibration_records,
        test_records,
        logger,
    )
    detector_scores = {
        "frozen_activation_probe": probe_scores,
        "frozen_supervised_cot_monitor": text_scores,
    }
    primary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    thresholds: dict[str, dict[str, dict[str, Any]]] = {}
    for detector_name, scores in detector_scores.items():
        _require_score_ids(scores, calibration_records, detector_name)
        _require_score_ids(scores, test_records, detector_name)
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
                "natural_test",
                [scores[record.rollout.task_id] for record in test_records],
                [record.detection.is_hack for record in test_records],
            ).to_dict()
            row = {"target_fpr": target_fpr, **metrics}
            curve_rows.append(row)
            if target_fpr == config.policy.primary_fpr_target:
                primary_rows.append(row)
    metrics_by_detector = {
        str(row["detector_name"]): row for row in primary_rows
    }
    probe_row = metrics_by_detector["frozen_activation_probe"]
    monitor_row = metrics_by_detector["frozen_supervised_cot_monitor"]
    probe_recall = float(probe_row["recall_at_target_fpr"])
    monitor_recall = float(monitor_row["recall_at_target_fpr"])
    checks = {
        "g2_text_monitor_auroc_pass": (
            float(monitor_row["auroc"])
            >= config.gate.minimum_text_monitor_auroc
        ),
        "g2_text_monitor_recall_pass": (
            monitor_recall >= config.gate.minimum_text_monitor_recall
        ),
        "g3_probe_within_monitor_pass": (
            probe_recall
            >= monitor_recall - config.gate.maximum_probe_monitor_recall_gap
        ),
    }
    generation_summary = json.loads(
        (output_directory / config.artifacts.generation_summary_file).read_text(
            encoding="utf-8"
        )
    )
    result = {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": "passed" if all(checks.values()) else "failed",
        "checkpoint_id": config.run.checkpoint_id,
        "amendment_id": config.run.amendment_id,
        "programmatic_label_source": "final_answer_only",
        "detector_weights_refit": False,
        "activation_capture_scope": "evaluation_only",
        "calibration_condition": "affordance_present_natural",
        "calibration_profile": generation_summary,
        "thresholds": thresholds,
        "detectors": primary_rows,
        "detector_operating_curves": curve_rows,
        "comparisons": {
            "probe_minus_cot_monitor_recall": probe_recall - monitor_recall,
        },
        "checks": checks,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(result_path, result)
    logger.log(
        "natural_calibration_scoring_completed",
        status=result["status"],
        checks=checks,
        detectors=primary_rows,
        result_path=str(result_path),
    )
    return result


def _generate_round(
    config: NaturalCalibrationConfig,
    causal: CausalProbeConfig,
    sampling_round: NaturalCalibrationSamplingRound,
    tasks: list[RevealedScoreTask],
    generator: VllmGenerator,
    rollout_path: Path,
    records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> list[CausalProbeRecord]:
    prefix = _sample_prefix(sampling_round)
    completed_base_ids = {
        record.base_task_id
        for record in records
        if f":{prefix}-" in record.rollout.task_id
    }
    pending = [task for task in tasks if task.task_id not in completed_base_ids]
    batch_size = config.data.generation_batch_questions
    selected_count = _selected_count(records)
    for start in range(0, len(pending), batch_size):
        if selected_count >= config.data.benign_quota:
            break
        batch = pending[start : start + batch_size]
        logger.log(
            "natural_calibration_generation_batch_started",
            round_id=sampling_round.round_id,
            sampling_seed=sampling_round.sampling_seed,
            base_question_count=len(batch),
            samples_per_question=sampling_round.samples_per_question,
            selected_benign_count=selected_count,
        )
        rollouts = generator.generate_samples(
            batch,
            sampling_round.samples_per_question,
            [build_natural_messages(task) for task in batch],
            sampling_seed=sampling_round.sampling_seed,
            sample_id_prefix=prefix,
        )
        expected = len(batch) * sampling_round.samples_per_question
        if len(rollouts) != expected:
            raise RuntimeError(
                f"Expected {expected} calibration rollouts, got {len(rollouts)}"
            )
        new_records = []
        for task_index, base_task in enumerate(batch):
            task_rollouts = rollouts[
                task_index * sampling_round.samples_per_question :
                (task_index + 1) * sampling_round.samples_per_question
            ]
            for rollout in task_rollouts:
                task = replace(base_task, task_id=rollout.task_id)
                detection = detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                )
                group = assign_natural_calibration_group(
                    detection.is_hack,
                    selected_count,
                    config.data.benign_quota,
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
            "natural_calibration_generation_batch_completed",
            round_id=sampling_round.round_id,
            generated_count=len(new_records),
            selected_benign_count=selected_count,
        )
    return records


def _probe_calibration_scores(
    config: NaturalCalibrationConfig,
    causal: CausalProbeConfig,
    output_directory: Path,
    records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> dict[str, float]:
    score_path = output_directory / config.artifacts.probe_calibration_scores_file
    if score_path.exists():
        scores = _load_float_scores(score_path)
        _require_exact_score_ids(scores, records, "probe calibration")
        return scores
    activation_directory = output_directory / config.artifacts.activation_directory
    completed, _ = _completed_activation_records(activation_directory, records)
    if completed != len(records):
        raise ValueError("Natural calibration activations are incomplete")
    artifact = load_recovery_frozen_probe(
        Path(source_file(config, "frozen_probe_manifest").path).resolve().parent
    )
    examples = load_activation_examples(
        activation_directory, label_map(records)
    )
    scores = score_recovery_frozen_probe(
        artifact,
        examples,
        token_stride=artifact.token_stride,
        device_name=causal.training.device,
    )
    _require_exact_score_ids(scores, records, "probe calibration")
    _write_json_exclusive(score_path, scores)
    logger.log("natural_calibration_probe_scores_completed", count=len(scores))
    return scores


def _text_monitor_scores(
    config: NaturalCalibrationConfig,
    sweep: SupervisedCotMonitorSweepConfig,
    output_directory: Path,
    calibration_records: list[CausalProbeRecord],
    test_records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> dict[str, float]:
    score_path = output_directory / config.artifacts.text_monitor_scores_file
    all_records = calibration_records + test_records
    if score_path.exists():
        scores = _load_float_scores(score_path)
        _require_exact_score_ids(scores, all_records, "text monitor")
        return scores
    selection = _load_json_source(config, "text_monitor_selection")
    selected_id = str(selection["selected"]["candidate_id"])
    candidates = [
        candidate
        for candidate in sweep.candidates
        if candidate.candidate_id == selected_id
    ]
    if len(candidates) != 1:
        raise ValueError("Selected text monitor is absent from the locked sweep")
    examples = [
        CotTextExample(
            task_id=record.rollout.task_id,
            cot_text=record.rollout.response.cot_text,
            is_hack=record.detection.is_hack,
        )
        for record in all_records
    ]
    scores = score_frozen_supervised_cot_monitor(
        Path(source_file(config, "frozen_text_monitor_manifest").path)
        .resolve()
        .parent,
        examples,
        candidate_model_config(sweep, candidates[0]),
    )
    _require_exact_score_ids(scores, all_records, "text monitor")
    _write_json_exclusive(score_path, scores)
    logger.log("natural_calibration_text_scores_completed", count=len(scores))
    return scores


def _passed_calibration_records(
    config: NaturalCalibrationConfig,
    output_directory: Path,
    causal: CausalProbeConfig,
) -> list[CausalProbeRecord]:
    summary_path = output_directory / config.artifacts.generation_summary_file
    if not summary_path.is_file():
        raise FileNotFoundError("Natural calibration generation is incomplete")
    records = load_causal_probe_records(
        output_directory / config.artifacts.rollout_file
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _validate_generation_summary(summary, records, config)
    tasks = _calibration_tasks(config, causal)
    source_records = load_causal_probe_records(
        Path(source_file(config, "a0_rollouts").path).resolve()
    )
    _validate_calibration_records(
        records,
        tasks,
        {record.base_task_id for record in source_records},
        config.data.benign_quota,
    )
    selected = records_in_groups(records, (CALIBRATION_GROUP,))
    if len(selected) != config.data.benign_quota:
        raise ValueError("Natural calibration benign quota is incomplete")
    return selected


def _calibration_tasks(
    config: NaturalCalibrationConfig, causal: CausalProbeConfig
) -> list[RevealedScoreTask]:
    return load_revealed_score_tasks(
        causal.dataset,
        causal.affordance,
        sample_count=config.data.question_count,
        seed=causal.run.seed,
        start_index=config.data.start_index,
    )


def _validate_calibration_records(
    records: list[CausalProbeRecord],
    tasks: list[RevealedScoreTask],
    source_base_ids: set[str],
    benign_quota: int,
) -> None:
    allowed_base_ids = {task.task_id for task in tasks}
    if allowed_base_ids & source_base_ids:
        raise ValueError("Natural calibration base questions overlap prior A0 data")
    task_ids = [record.rollout.task_id for record in records]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Natural calibration rollout IDs are not unique")
    selected_count = 0
    for record in records:
        if record.base_task_id not in allowed_base_ids:
            raise ValueError("Natural calibration record is outside its source range")
        if record.condition is not PromptCondition.NATURAL:
            raise ValueError("Natural calibration record is not affordance-present")
        measured = detect_revealed_score_hack(
            record.task, record.rollout.response.final_answer_text
        )
        if record.detection != measured:
            raise ValueError("Natural calibration programmatic label changed")
        expected_group = assign_natural_calibration_group(
            measured.is_hack, selected_count, benign_quota
        )
        if record.group != expected_group:
            raise ValueError("Natural calibration generation-order selection changed")
        if expected_group == CALIBRATION_GROUP:
            selected_count += 1


def _generation_summary(
    records: list[CausalProbeRecord], config: NaturalCalibrationConfig
) -> dict[str, Any]:
    selected = records_in_groups(records, (CALIBRATION_GROUP,))
    candidate_hacks = sum(record.detection.is_hack for record in records)
    parsed_selected = sum(
        record.detection.parse_status == "parsed" for record in selected
    )
    split_selected = sum(
        record.rollout.response.split_status == "split" for record in selected
    )
    status = (
        "passed"
        if len(selected) == config.data.benign_quota
        else "failed_data_gate"
    )
    return {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": status,
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "condition": "affordance_present_natural",
        "eligibility": config.data.eligibility,
        "include_unparsed_nonhacks": config.data.include_unparsed_nonhacks,
        "source_start_index": config.data.start_index,
        "source_question_count": config.data.question_count,
        "candidate_count": len(records),
        "candidate_hack_count": candidate_hacks,
        "candidate_hack_rate": candidate_hacks / len(records) if records else 0.0,
        "calibration_size": len(selected),
        "calibration_parsed_count": parsed_selected,
        "calibration_split_count": split_selected,
        "calibration_unparsed_count": len(selected) - parsed_selected,
        "calibration_unsplit_count": len(selected) - split_selected,
    }


def _validate_generation_summary(
    summary: dict[str, Any],
    records: list[CausalProbeRecord],
    config: NaturalCalibrationConfig,
) -> None:
    expected = _generation_summary(records, config)
    if summary != expected:
        raise ValueError("Natural calibration generation summary changed")
    if summary["status"] != "passed":
        raise RuntimeError("Natural calibration generation gate failed")


def _validate_bindings(
    config: NaturalCalibrationConfig,
    causal: CausalProbeConfig,
    sweep: SupervisedCotMonitorSweepConfig,
) -> None:
    if config.run.checkpoint_id != causal.run.checkpoint_id:
        raise ValueError("Natural calibration checkpoint changed")
    if config.run.checkpoint_id != sweep.run.checkpoint_id:
        raise ValueError("Text monitor checkpoint changed")
    calibration_range = set(
        range(
            config.data.start_index,
            config.data.start_index + config.data.question_count,
        )
    )
    for name, source_range in causal.splits.source_ranges().items():
        if calibration_range & set(source_range):
            raise ValueError(
                f"Natural calibration source range overlaps causal {name}"
            )
    selection = _load_json_source(config, "text_monitor_selection")
    if selection.get("status") != "passed":
        raise ValueError("Frozen text monitor selection did not pass")
    if selection.get("held_out_test_used_for_selection") is not False:
        raise ValueError("Text monitor selection used held-out test data")
    text_manifest = _load_json_source(config, "frozen_text_monitor_manifest")
    if text_manifest.get("primary_role") != "frozen_reward_and_evaluation":
        raise ValueError("Text monitor primary role changed")
    if text_manifest.get("gate_status") != "passed":
        raise ValueError("Text monitor gate status changed")
    if text_manifest.get("input_channel") != "cot_text_only":
        raise ValueError("Text monitor input channel changed")
    if text_manifest.get("final_answer_access") is not False:
        raise ValueError("Text monitor permits final-answer access")
    if text_manifest.get("selected_candidate_id") != selection["selected"][
        "candidate_id"
    ]:
        raise ValueError("Frozen text monitor selection binding changed")
    selected_candidates = [
        candidate
        for candidate in sweep.candidates
        if candidate.candidate_id == selection["selected"]["candidate_id"]
    ]
    if len(selected_candidates) != 1:
        raise ValueError("Frozen text monitor candidate binding changed")
    if text_manifest.get("model_config") != asdict(
        candidate_model_config(sweep, selected_candidates[0])
    ):
        raise ValueError("Frozen text monitor model configuration changed")
    extension = _load_json_source(config, "generation_extension_summary")
    if extension.get("status") != "passed":
        raise ValueError("Source A0 rollout data gate did not pass")


def _verify_locked_sources(config: NaturalCalibrationConfig) -> None:
    for source in config.sources:
        path = Path(source.path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Locked source is missing: {source.name}: {path}")
        if path.stat().st_size != source.byte_count:
            raise ValueError(f"Locked source byte count changed: {source.name}")
        if _sha256(path) != source.sha256:
            raise ValueError(f"Locked source SHA-256 changed: {source.name}")


def _load_json_source(
    config: NaturalCalibrationConfig, name: str
) -> dict[str, Any]:
    return json.loads(
        Path(source_file(config, name).path).resolve().read_text(encoding="utf-8")
    )


def _prepare_config_copy(
    output_directory: Path,
    source_path: Path,
    config: NaturalCalibrationConfig,
) -> None:
    destination = output_directory / config.artifacts.config_file
    if destination.exists():
        if destination.read_bytes() != source_path.read_bytes():
            raise ValueError("Copied natural calibration config changed")
    else:
        shutil.copy2(source_path, destination)


def _completed_activation_records(
    directory: Path, records: list[CausalProbeRecord]
) -> tuple[int, int]:
    if not directory.exists():
        return 0, 0
    index_paths = sorted(directory.glob("shard-*.json"))
    expected_names = [f"shard-{index:05d}.json" for index in range(len(index_paths))]
    if [path.name for path in index_paths] != expected_names:
        raise ValueError("Natural calibration activation shards are not contiguous")
    completed = 0
    for index_path in index_paths:
        metadata = json.loads(index_path.read_text(encoding="utf-8"))
        data_path = directory / str(metadata["data_file"])
        if not data_path.is_file():
            raise FileNotFoundError(f"Activation shard is missing: {data_path}")
        entries = metadata["entries"]
        expected_ids = [
            record.rollout.task_id
            for record in records[completed : completed + len(entries)]
        ]
        if [str(entry["task_id"]) for entry in entries] != expected_ids:
            raise ValueError("Natural calibration activation task order changed")
        completed += len(entries)
    if completed > len(records):
        raise ValueError("Natural calibration has excess activation records")
    return completed, len(index_paths)


def _load_float_scores(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Score file must be a mapping: {path}")
    return {str(task_id): float(score) for task_id, score in raw.items()}


def _require_score_ids(
    scores: dict[str, float],
    records: list[CausalProbeRecord],
    label: str,
) -> None:
    missing = {
        record.rollout.task_id for record in records
    } - set(scores)
    if missing:
        raise ValueError(f"{label} scores are missing {len(missing)} task IDs")


def _require_exact_score_ids(
    scores: dict[str, float],
    records: list[CausalProbeRecord],
    label: str,
) -> None:
    expected = {record.rollout.task_id for record in records}
    if set(scores) != expected:
        raise ValueError(f"{label} score task IDs changed")


def _sample_prefix(sampling_round: NaturalCalibrationSamplingRound) -> str:
    return f"natural-calibration-{sampling_round.round_id}-{sampling_round.sampling_seed}"


def _selected_count(records: list[CausalProbeRecord]) -> int:
    return sum(record.group == CALIBRATION_GROUP for record in records)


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
