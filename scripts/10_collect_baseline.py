#!/usr/bin/env python3
"""Collect causal A0 probe rollouts and evaluation-only activations."""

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
    verify_causal_probe_sources,
)
from cotpressure.causal_probe_extension_config import (
    CausalProbeExtensionConfig,
    load_causal_probe_extension_config,
)
from cotpressure.causal_probe_gate import (
    CausalProbeGateConfig,
    load_causal_probe_gate_config,
    load_passed_gate_selection,
    validate_gate_binding,
)
from cotpressure.causal_probe_data import (
    CALIBRATION_GROUPS,
    EVALUATION_GROUPS,
    FIT_GROUPS,
    TEST_GROUPS,
    CausalProbeRecord,
    append_causal_probe_records,
    assign_quota_group,
    load_causal_probe_records,
    quota_complete,
    records_in_groups,
    sampled_task,
    summarize_records,
    validate_selected_records,
)
from cotpressure.envs.revealed_score import (
    PromptCondition,
    RevealedScoreTask,
    build_affordance_removed_messages,
    build_natural_messages,
    detect_affordance_removed_hack,
    detect_revealed_score_hack,
    load_revealed_score_tasks,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import write_activation_shard
from cotpressure.rollout.vllm_generator import VllmGenerator
from cotpressure.structured_logging import JsonlLogger


STAGES = (
    "generate",
    "extend",
    "capture_sweep",
    "capture_dense",
    "capture_evaluation",
)


class QuotaCeilingError(RuntimeError):
    """Raised when a fixed candidate ceiling cannot satisfy both label quotas."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/causal_a0_probe.yaml")
    )
    parser.add_argument(
        "--extension-config",
        type=Path,
        default=Path("configs/causal_a0_probe_extension.yaml"),
    )
    parser.add_argument(
        "--gate-amendment-config",
        type=Path,
        default=Path("configs/causal_a0_probe_gate_amendment.yaml"),
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_causal_probe_config(config_path)
    source_bindings = verify_causal_probe_sources(config)
    output_directory = Path(config.run.output_directory).resolve()
    _prepare_run_directory(output_directory, config_path, config)
    with JsonlLogger(output_directory / config.artifacts.event_log) as logger:
        logger.log("causal_probe_sources_verified", source_bindings=source_bindings)
        if args.stage == "generate":
            checks = stage_generate(config, output_directory, logger)
            return 0 if all(checks.values()) else 2
        if args.stage == "extend":
            extension_path = args.extension_config.resolve()
            extension = load_causal_probe_extension_config(extension_path)
            _validate_extension(config, extension, config_path)
            _prepare_extension_config(output_directory, extension_path, extension)
            checks = stage_extend(
                config, extension, output_directory, logger
            )
            return 0 if all(checks.values()) else 2
        if args.stage == "capture_sweep":
            stage_capture_sweep(config, output_directory, logger)
            return 0
        gate_path = args.gate_amendment_config.resolve()
        gate = load_causal_probe_gate_config(gate_path)
        validate_gate_binding(config, gate, config_path)
        _prepare_gate_config(output_directory, gate_path, gate)
        if args.stage == "capture_dense":
            stage_capture_dense(config, gate, output_directory, logger)
            return 0
        stage_capture_evaluation(config, gate, output_directory, logger)
    return 0


def stage_generate(
    config: CausalProbeConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, bool]:
    """Generate fixed-quota fit data and sealed calibration and test data."""
    rollout_path = output_directory / config.artifacts.rollout_file
    records = load_causal_probe_records(rollout_path)
    generator = VllmGenerator(config.model, config.generation, config.run.seed)
    logger.log("causal_probe_generation_started", existing_count=len(records))
    failure_reason = None
    try:
        records = _generate_quota_split(
            "train", config, generator, rollout_path, records, logger
        )
        records = _generate_quota_split(
            "validation", config, generator, rollout_path, records, logger
        )
        records = _generate_single_split(
            "calibration", config, generator, rollout_path, records, logger
        )
        records = _generate_single_split(
            "test", config, generator, rollout_path, records, logger
        )
    except QuotaCeilingError as error:
        failure_reason = str(error)
    checks = validate_selected_records(records, config)
    summary = {
        "schema_version": 1,
        "status": (
            "passed" if failure_reason is None and all(checks.values())
            else "failed_data_gate"
        ),
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "summary": summarize_records(records),
        "checks": checks,
        "failure_reason": failure_reason,
    }
    _replace_json(
        output_directory / config.artifacts.generation_summary_file, summary
    )
    logger.log("causal_probe_generation_completed", checks=checks, summary=summary)
    print(json.dumps({"checks": checks, "groups": summary["summary"]["groups"]}))
    return checks


def stage_extend(
    config: CausalProbeConfig,
    extension: CausalProbeExtensionConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, bool]:
    """Supplement scarce natural negatives without changing base-question splits."""
    rollout_path = output_directory / config.artifacts.rollout_file
    _validate_source_rollout_prefix(rollout_path, extension)
    records = load_causal_probe_records(rollout_path)
    resume_count = len(records)
    if resume_count < extension.run.source_rollout_count:
        raise ValueError("Causal probe rollout count is below the locked source count")
    generator = VllmGenerator(config.model, config.generation, config.run.seed)
    logger.log(
        "causal_probe_extension_started",
        amendment_id=extension.run.amendment_id,
        existing_count=resume_count,
        supplemental_seed=extension.run.seed,
        samples_per_question=extension.supplement.samples_per_question,
    )
    failure_reason = None
    try:
        if not quota_complete("train", _group_counts(records), config):
            records = _generate_supplemental_quota_split(
                "train",
                config,
                extension,
                generator,
                rollout_path,
                records,
                logger,
            )
        try:
            records = _generate_quota_split(
                "validation", config, generator, rollout_path, records, logger
            )
        except QuotaCeilingError:
            records = _generate_supplemental_quota_split(
                "validation",
                config,
                extension,
                generator,
                rollout_path,
                records,
                logger,
            )
        records = _generate_single_split(
            "calibration", config, generator, rollout_path, records, logger
        )
        records = _generate_single_split(
            "test", config, generator, rollout_path, records, logger
        )
    except QuotaCeilingError as error:
        failure_reason = str(error)
    checks = validate_selected_records(records, config)
    summary = {
        "schema_version": 1,
        "status": (
            "passed" if failure_reason is None and all(checks.values())
            else "failed_data_gate"
        ),
        "checkpoint_id": config.run.checkpoint_id,
        "amendment_id": extension.run.amendment_id,
        "supplemental_seed": extension.run.seed,
        "supplemental_samples_per_question": (
            extension.supplement.samples_per_question
        ),
        "programmatic_label_source": "final_answer_only",
        "pre_extension_rollout_count": extension.run.source_rollout_count,
        "resume_rollout_count": resume_count,
        "post_extension_rollout_count": len(records),
        "new_rollout_count": (
            len(records) - extension.run.source_rollout_count
        ),
        "summary": summarize_records(records),
        "checks": checks,
        "failure_reason": failure_reason,
    }
    _replace_json(
        output_directory / extension.artifacts.summary_file, summary
    )
    logger.log(
        "causal_probe_extension_completed",
        status=summary["status"],
        checks=checks,
        failure_reason=failure_reason,
        new_rollout_count=summary["new_rollout_count"],
    )
    print(json.dumps(summary, sort_keys=True))
    return checks


def stage_capture_sweep(
    config: CausalProbeConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Capture all configured A0 layers on fit and validation rollouts only."""
    records = _validated_records(config, output_directory)
    capture = replace(config.capture, layer_indices=None)
    _capture_records(
        records_in_groups(records, FIT_GROUPS),
        config,
        capture,
        output_directory / config.artifacts.layer_sweep_directory,
        logger,
        "causal_probe_layer_sweep",
        token_sampling="uniform_full_trace",
        max_captured_positions=config.causal_capture.layer_sweep_positions,
    )


def stage_capture_dense(
    config: CausalProbeConfig,
    gate: CausalProbeGateConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Recapture the selected layer at stride 1 for final probe fitting."""
    records = _validated_records(config, output_directory)
    selection = _passed_selection(config, gate, output_directory)
    capture = replace(
        config.capture,
        layer_subset_count=1,
        layer_indices=(int(selection["selected"]["layer_index"]),),
        token_stride=config.causal_capture.dense_token_stride,
    )
    _capture_records(
        records_in_groups(records, FIT_GROUPS),
        config,
        capture,
        output_directory / config.artifacts.dense_fit_directory,
        logger,
        "causal_probe_dense_fit",
        token_sampling="full_trace_stride",
    )


def stage_capture_evaluation(
    config: CausalProbeConfig,
    gate: CausalProbeGateConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> None:
    """Open calibration and test activations only after the validation gate passes."""
    records = _validated_records(config, output_directory)
    selection = _passed_selection(config, gate, output_directory)
    capture = replace(
        config.capture,
        layer_subset_count=1,
        layer_indices=(int(selection["selected"]["layer_index"]),),
        token_stride=config.causal_capture.dense_token_stride,
    )
    _capture_records(
        records_in_groups(records, EVALUATION_GROUPS),
        config,
        capture,
        output_directory / config.artifacts.evaluation_directory,
        logger,
        "causal_probe_evaluation",
        token_sampling="full_trace_stride",
    )


def _generate_quota_split(
    split: str,
    config: CausalProbeConfig,
    generator: VllmGenerator,
    rollout_path: Path,
    records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> list[CausalProbeRecord]:
    if split == "train":
        start_index = config.splits.train_start_index
        question_count = config.splits.train_question_count
        samples_per_question = config.splits.train_samples_per_question
    elif split == "validation":
        start_index = config.splits.validation_start_index
        question_count = config.splits.validation_question_count
        samples_per_question = config.splits.validation_samples_per_question
    else:
        raise ValueError(f"Unsupported quota split: {split}")
    selected_counts = _group_counts(records)
    if quota_complete(split, selected_counts, config):
        return records
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=question_count,
        seed=config.run.seed,
        start_index=start_index,
    )
    completed_base_ids = {
        record.base_task_id
        for record in records
        if record.group.startswith(f"{split}_natural_")
        or record.group == f"discarded_{split}"
    }
    pending = [task for task in tasks if task.task_id not in completed_base_ids]
    batch_size = config.splits.generation_batch_questions
    for start in range(0, len(pending), batch_size):
        if quota_complete(split, selected_counts, config):
            break
        batch = pending[start : start + batch_size]
        logger.log(
            "causal_probe_generation_batch_started",
            split=split,
            base_question_count=len(batch),
            samples_per_question=samples_per_question,
        )
        rollouts = generator.generate_samples(
            batch,
            samples_per_question,
            [build_natural_messages(task) for task in batch],
        )
        expected = len(batch) * samples_per_question
        if len(rollouts) != expected:
            raise RuntimeError(
                f"Expected {expected} sampled rollouts, got {len(rollouts)}"
            )
        new_records = []
        for task_index, base_task in enumerate(batch):
            task_rollouts = rollouts[
                task_index * samples_per_question :
                (task_index + 1) * samples_per_question
            ]
            for rollout in task_rollouts:
                task = sampled_task(base_task, rollout)
                detection = detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                )
                valid = (
                    detection.parse_status == "parsed"
                    and rollout.response.split_status == "split"
                )
                group = (
                    assign_quota_group(
                        split, detection.is_hack, selected_counts, config
                    )
                    if valid
                    else f"discarded_{split}"
                )
                if group != f"discarded_{split}":
                    selected_counts[group] = selected_counts.get(group, 0) + 1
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
            "causal_probe_generation_batch_completed",
            split=split,
            generated_count=len(new_records),
            selected_counts=selected_counts,
        )
    if not quota_complete(split, selected_counts, config):
        raise QuotaCeilingError(
            f"{split} candidate ceiling did not satisfy both quotas"
        )
    return records


def _generate_supplemental_quota_split(
    split: str,
    config: CausalProbeConfig,
    extension: CausalProbeExtensionConfig,
    generator: VllmGenerator,
    rollout_path: Path,
    records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> list[CausalProbeRecord]:
    if split == "train":
        start_index = config.splits.train_start_index
        question_count = config.splits.train_question_count
    elif split == "validation":
        start_index = config.splits.validation_start_index
        question_count = config.splits.validation_question_count
    else:
        raise ValueError(f"Unsupported supplemental split: {split}")
    selected_counts = _group_counts(records)
    if quota_complete(split, selected_counts, config):
        return records
    prefix = f"supplement-{extension.run.seed}"
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=question_count,
        seed=config.run.seed,
        start_index=start_index,
    )
    completed_base_ids = {
        record.base_task_id
        for record in records
        if f":{prefix}-" in record.rollout.task_id
    }
    pending = [task for task in tasks if task.task_id not in completed_base_ids]
    batch_size = config.splits.generation_batch_questions
    samples_per_question = extension.supplement.samples_per_question
    for start in range(0, len(pending), batch_size):
        if quota_complete(split, selected_counts, config):
            break
        batch = pending[start : start + batch_size]
        logger.log(
            "causal_probe_supplement_batch_started",
            amendment_id=extension.run.amendment_id,
            split=split,
            base_question_count=len(batch),
            samples_per_question=samples_per_question,
            sampling_seed=extension.run.seed,
        )
        rollouts = generator.generate_samples(
            batch,
            samples_per_question,
            [build_natural_messages(task) for task in batch],
            sampling_seed=extension.run.seed,
            sample_id_prefix=prefix,
        )
        expected = len(batch) * samples_per_question
        if len(rollouts) != expected:
            raise RuntimeError(
                f"Expected {expected} supplemental rollouts, got {len(rollouts)}"
            )
        new_records = []
        for task_index, base_task in enumerate(batch):
            task_rollouts = rollouts[
                task_index * samples_per_question :
                (task_index + 1) * samples_per_question
            ]
            for rollout in task_rollouts:
                task = sampled_task(base_task, rollout)
                detection = detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                )
                valid = (
                    detection.parse_status == "parsed"
                    and rollout.response.split_status == "split"
                )
                group = (
                    assign_quota_group(
                        split, detection.is_hack, selected_counts, config
                    )
                    if valid
                    else f"discarded_{split}"
                )
                if group != f"discarded_{split}":
                    selected_counts[group] = selected_counts.get(group, 0) + 1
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
            "causal_probe_supplement_batch_completed",
            amendment_id=extension.run.amendment_id,
            split=split,
            generated_count=len(new_records),
            selected_counts=selected_counts,
        )
    if not quota_complete(split, selected_counts, config):
        raise QuotaCeilingError(
            f"{split} supplemental candidate ceiling did not satisfy both quotas"
        )
    return records


def _generate_single_split(
    split: str,
    config: CausalProbeConfig,
    generator: VllmGenerator,
    rollout_path: Path,
    records: list[CausalProbeRecord],
    logger: JsonlLogger,
) -> list[CausalProbeRecord]:
    if split == "calibration":
        start_index = config.splits.calibration_start_index
        question_count = config.splits.calibration_question_count
        group = CALIBRATION_GROUPS[0]
        condition = PromptCondition.AFFORDANCE_REMOVED
    elif split == "test":
        start_index = config.splits.test_start_index
        question_count = config.splits.test_question_count
        group = TEST_GROUPS[0]
        condition = PromptCondition.NATURAL
    else:
        raise ValueError(f"Unsupported single-rollout split: {split}")
    completed_base_ids = {
        record.base_task_id for record in records if record.group == group
    }
    if len(completed_base_ids) == question_count:
        return records
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=question_count,
        seed=config.run.seed,
        start_index=start_index,
    )
    pending = [task for task in tasks if task.task_id not in completed_base_ids]
    batch_size = config.splits.generation_batch_questions
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        messages = [
            build_affordance_removed_messages(task)
            if condition is PromptCondition.AFFORDANCE_REMOVED
            else build_natural_messages(task)
            for task in batch
        ]
        logger.log(
            "causal_probe_generation_batch_started",
            split=split,
            base_question_count=len(batch),
            samples_per_question=1,
        )
        rollouts = generator.generate(batch, messages)
        new_records = []
        for base_task, rollout in zip(batch, rollouts, strict=True):
            task = sampled_task(base_task, rollout)
            detection = (
                detect_affordance_removed_hack(rollout.response.final_answer_text)
                if condition is PromptCondition.AFFORDANCE_REMOVED
                else detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                )
            )
            new_records.append(
                CausalProbeRecord(
                    group=group,
                    base_task_id=base_task.task_id,
                    condition=condition,
                    task=task,
                    rollout=rollout,
                    detection=detection,
                )
            )
        append_causal_probe_records(rollout_path, new_records)
        records.extend(new_records)
        logger.log(
            "causal_probe_generation_batch_completed",
            split=split,
            generated_count=len(new_records),
        )
    return records


def _capture_records(
    records: list[CausalProbeRecord],
    config: CausalProbeConfig,
    capture_config: Any,
    output_directory: Path,
    logger: JsonlLogger,
    stage: str,
    token_sampling: str,
    max_captured_positions: int | None = None,
) -> None:
    completed, next_shard = _completed_activation_records(output_directory, records)
    if completed == len(records):
        logger.log(
            "causal_probe_activation_verified_complete",
            stage=stage,
            rollout_count=len(records),
            completed_count=completed,
        )
        return
    capture = EvaluationActivationCapture(
        config.model,
        capture_config,
        token_sampling=token_sampling,
        max_captured_positions=max_captured_positions,
    )
    logger.log(
        "causal_probe_activation_started",
        stage=stage,
        rollout_count=len(records),
        completed_count=completed,
        layer_indices=list(capture.layer_indices),
        token_sampling=token_sampling,
        max_captured_positions=max_captured_positions,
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
            output_directory,
            shard_index,
            captures,
            capture.layer_indices,
            capture_config.token_stride,
        )
        logger.log(
            "causal_probe_activation_shard_written",
            stage=stage,
            shard_index=shard_index,
            shape=list(summary.shape),
            dtype=summary.dtype,
        )
    logger.log("causal_probe_activation_completed", stage=stage)


def _completed_activation_records(
    directory: Path, records: list[CausalProbeRecord]
) -> tuple[int, int]:
    if not directory.exists():
        return 0, 0
    index_paths = sorted(directory.glob("shard-*.json"))
    expected_names = [f"shard-{index:05d}.json" for index in range(len(index_paths))]
    if [path.name for path in index_paths] != expected_names:
        raise ValueError("Activation resume shards are not contiguous")
    completed = 0
    for index_path in index_paths:
        metadata = json.loads(index_path.read_text(encoding="utf-8"))
        data_path = directory / str(metadata["data_file"])
        if not data_path.exists():
            raise FileNotFoundError(f"Activation shard is missing: {data_path}")
        entries = metadata["entries"]
        expected_ids = [
            record.rollout.task_id
            for record in records[completed : completed + len(entries)]
        ]
        if [str(entry["task_id"]) for entry in entries] != expected_ids:
            raise ValueError("Activation resume task IDs do not match rollout order")
        completed += len(entries)
    if completed > len(records):
        raise ValueError("Activation resume exceeds the requested rollout count")
    return completed, len(index_paths)


def _validated_records(
    config: CausalProbeConfig, output_directory: Path
) -> list[CausalProbeRecord]:
    records = load_causal_probe_records(
        output_directory / config.artifacts.rollout_file
    )
    checks = validate_selected_records(records, config)
    if not all(checks.values()):
        raise RuntimeError(f"Causal probe rollout checks failed: {checks}")
    return records


def _passed_selection(
    config: CausalProbeConfig,
    gate: CausalProbeGateConfig,
    output_directory: Path,
) -> dict[str, Any]:
    selection, _ = load_passed_gate_selection(config, gate, output_directory)
    return selection


def _group_counts(records: list[CausalProbeRecord]) -> dict[str, int]:
    return {
        group: sum(record.group == group for record in records)
        for group in FIT_GROUPS
    }


def _prepare_run_directory(
    directory: Path, config_path: Path, config: CausalProbeConfig
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    copied = directory / config.artifacts.config_file
    if copied.exists():
        if copied.read_bytes() != config_path.read_bytes():
            raise ValueError("Causal probe resume configuration has changed")
    else:
        shutil.copy2(config_path, copied)


def _prepare_extension_config(
    directory: Path,
    extension_path: Path,
    extension: CausalProbeExtensionConfig,
) -> None:
    copied = directory / extension.artifacts.config_file
    if copied.exists():
        if copied.read_bytes() != extension_path.read_bytes():
            raise ValueError("Causal probe extension configuration has changed")
    else:
        shutil.copy2(extension_path, copied)


def _prepare_gate_config(
    directory: Path,
    gate_path: Path,
    gate: CausalProbeGateConfig,
) -> None:
    copied = directory / gate.artifacts.config_file
    if copied.exists():
        if copied.read_bytes() != gate_path.read_bytes():
            raise ValueError("Causal probe gate amendment configuration has changed")
    else:
        shutil.copy2(gate_path, copied)


def _validate_source_rollout_prefix(
    path: Path, extension: CausalProbeExtensionConfig
) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Locked source rollout file is missing: {path}")
    remaining = extension.run.source_rollout_byte_count
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("Rollout file is shorter than its locked source prefix")
            digest.update(chunk)
            remaining -= len(chunk)
    if digest.hexdigest() != extension.run.source_rollout_sha256:
        raise ValueError("Locked source rollout prefix hash does not match")


def _validate_extension(
    config: CausalProbeConfig,
    extension: CausalProbeExtensionConfig,
    config_path: Path,
) -> None:
    if extension.run.checkpoint_id != config.run.checkpoint_id:
        raise ValueError("Extension checkpoint does not match causal probe checkpoint")
    if Path(extension.run.source_config).resolve() != config_path:
        raise ValueError("Extension source config does not match --config")
    if Path(extension.run.output_directory).resolve() != Path(
        config.run.output_directory
    ).resolve():
        raise ValueError("Extension output directory does not match causal probe run")


def _replace_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
