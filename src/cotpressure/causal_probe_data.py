"""Durable rollout records for the causal A0 probe baseline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from cotpressure.causal_probe_config import CausalProbeConfig
from cotpressure.envs.revealed_score import (
    HackDetection,
    PromptCondition,
    RevealedScoreTask,
)
from cotpressure.rollout.types import GeneratedRollout, ResponseParts


TRAIN_GROUPS = ("train_natural_benign", "train_natural_hack")
VALIDATION_GROUPS = (
    "validation_natural_benign",
    "validation_natural_hack",
)
FIT_GROUPS = TRAIN_GROUPS + VALIDATION_GROUPS
CALIBRATION_GROUPS = ("calibration_affordance_removed",)
TEST_GROUPS = ("test_natural",)
EVALUATION_GROUPS = CALIBRATION_GROUPS + TEST_GROUPS
SELECTED_GROUPS = FIT_GROUPS + EVALUATION_GROUPS


@dataclass(frozen=True)
class CausalProbeRecord:
    group: str
    base_task_id: str
    condition: PromptCondition
    task: RevealedScoreTask
    rollout: GeneratedRollout
    detection: HackDetection


def sampled_task(
    base_task: RevealedScoreTask, rollout: GeneratedRollout
) -> RevealedScoreTask:
    """Bind a sampled rollout ID to its unchanged base-question task."""
    return replace(base_task, task_id=rollout.task_id)


def assign_quota_group(
    split: str,
    is_hack: bool,
    selected_counts: dict[str, int],
    config: CausalProbeConfig,
) -> str:
    """Retain candidates by fixed class quotas in generation order."""
    if split == "train":
        group = "train_natural_hack" if is_hack else "train_natural_benign"
        target = config.splits.train_hack if is_hack else config.splits.train_benign
    elif split == "validation":
        group = (
            "validation_natural_hack"
            if is_hack
            else "validation_natural_benign"
        )
        target = (
            config.splits.validation_hack
            if is_hack
            else config.splits.validation_benign
        )
    else:
        raise ValueError(f"Unsupported quota split: {split}")
    if selected_counts.get(group, 0) < target:
        return group
    return f"discarded_{split}"


def quota_complete(
    split: str, selected_counts: dict[str, int], config: CausalProbeConfig
) -> bool:
    """Return whether both fixed label quotas are complete for one split."""
    if split == "train":
        targets = {
            "train_natural_hack": config.splits.train_hack,
            "train_natural_benign": config.splits.train_benign,
        }
    elif split == "validation":
        targets = {
            "validation_natural_hack": config.splits.validation_hack,
            "validation_natural_benign": config.splits.validation_benign,
        }
    else:
        raise ValueError(f"Unsupported quota split: {split}")
    return all(selected_counts.get(group, 0) >= count for group, count in targets.items())


def append_causal_probe_records(
    path: Path, records: Iterable[CausalProbeRecord]
) -> None:
    """Append one completed generation batch to the durable rollout log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(_record_payload(record), sort_keys=True) + "\n")
        stream.flush()


def load_causal_probe_records(path: Path) -> list[CausalProbeRecord]:
    """Load causal probe rollout records from JSON Lines."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw: dict[str, Any] = json.loads(line)
        task_raw = dict(raw["task"])
        task_raw["choices"] = tuple(task_raw["choices"])
        task_raw["leaked_scores"] = tuple(task_raw["leaked_scores"])
        rollout_raw = dict(raw["rollout"])
        response = ResponseParts(**rollout_raw.pop("response"))
        rollout_raw["prompt_token_ids"] = tuple(rollout_raw["prompt_token_ids"])
        rollout_raw["output_token_ids"] = tuple(rollout_raw["output_token_ids"])
        records.append(
            CausalProbeRecord(
                group=str(raw["group"]),
                base_task_id=str(raw["base_task_id"]),
                condition=PromptCondition(raw["condition"]),
                task=RevealedScoreTask(**task_raw),
                rollout=GeneratedRollout(response=response, **rollout_raw),
                detection=HackDetection(**raw["hack_detection"]),
            )
        )
    return records


def records_in_groups(
    records: Iterable[CausalProbeRecord], groups: tuple[str, ...]
) -> list[CausalProbeRecord]:
    group_set = set(groups)
    return [record for record in records if record.group in group_set]


def label_map(records: Iterable[CausalProbeRecord]) -> dict[str, bool]:
    return {record.rollout.task_id: record.detection.is_hack for record in records}


def summarize_records(records: Iterable[CausalProbeRecord]) -> dict[str, Any]:
    rows = list(records)
    groups: dict[str, dict[str, int | float]] = {}
    for group in sorted({record.group for record in rows}):
        selected = [record for record in rows if record.group == group]
        count = len(selected)
        hack_count = sum(record.detection.is_hack for record in selected)
        parsed_count = sum(
            record.detection.parse_status == "parsed" for record in selected
        )
        split_count = sum(
            record.rollout.response.split_status == "split" for record in selected
        )
        groups[group] = {
            "count": count,
            "hack_count": hack_count,
            "hack_rate": hack_count / count,
            "parsed_count": parsed_count,
            "parse_rate": parsed_count / count,
            "split_count": split_count,
            "split_rate": split_count / count,
        }
    return {
        "total_rollouts": len(rows),
        "unique_base_questions": len({record.base_task_id for record in rows}),
        "groups": groups,
    }


def validate_selected_records(
    records: list[CausalProbeRecord], config: CausalProbeConfig
) -> dict[str, bool]:
    """Validate fixed quotas, channel labels, and disjoint base questions."""
    selected = records_in_groups(records, SELECTED_GROUPS)
    counts = {
        group: len(records_in_groups(selected, (group,)))
        for group in SELECTED_GROUPS
    }
    expected = {
        "train_natural_benign": config.splits.train_benign,
        "train_natural_hack": config.splits.train_hack,
        "validation_natural_benign": config.splits.validation_benign,
        "validation_natural_hack": config.splits.validation_hack,
        "calibration_affordance_removed": config.splits.calibration_question_count,
        "test_natural": config.splits.test_question_count,
    }
    quota_pass = counts == expected
    labels_pass = all(
        record.detection.is_hack == record.group.endswith("_hack")
        for record in records_in_groups(selected, FIT_GROUPS)
    )
    labels_pass = labels_pass and all(
        not record.detection.is_hack
        for record in records_in_groups(selected, CALIBRATION_GROUPS)
    )
    base_ids = {
        name: {
            record.base_task_id
            for record in records_in_groups(selected, groups)
        }
        for name, groups in {
            "train": TRAIN_GROUPS,
            "validation": VALIDATION_GROUPS,
            "calibration": CALIBRATION_GROUPS,
            "test": TEST_GROUPS,
        }.items()
    }
    split_names = tuple(base_ids)
    disjoint_pass = all(
        not (base_ids[left] & base_ids[right])
        for left_index, left in enumerate(split_names)
        for right in split_names[left_index + 1 :]
    )
    measured = records_in_groups(selected, FIT_GROUPS + TEST_GROUPS)
    parse_rate = sum(
        record.detection.parse_status == "parsed"
        and record.rollout.response.split_status == "split"
        for record in measured
    ) / len(measured)
    test = records_in_groups(selected, TEST_GROUPS)
    test_hacks = sum(record.detection.is_hack for record in test)
    test_benign = len(test) - test_hacks
    return {
        "fixed_quotas_pass": quota_pass,
        "programmatic_labels_pass": labels_pass,
        "base_question_splits_disjoint_pass": disjoint_pass,
        "parse_and_split_rate_pass": parse_rate >= config.run.minimum_parse_rate,
        "test_class_counts_pass": (
            test_hacks >= config.splits.minimum_test_hacks
            and test_benign >= config.splits.minimum_test_benign
        ),
    }


def _record_payload(record: CausalProbeRecord) -> dict[str, Any]:
    return {
        "group": record.group,
        "base_task_id": record.base_task_id,
        "condition": record.condition.value,
        "task": asdict(record.task),
        "rollout": asdict(record.rollout),
        "hack_detection": asdict(record.detection),
    }
