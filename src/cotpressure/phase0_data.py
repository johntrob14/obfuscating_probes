"""Phase 0 rollout groups and durable records."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cotpressure.envs.revealed_score import (
    HackDetection,
    PromptCondition,
    RevealedScoreTask,
)
from cotpressure.phase0_config import Phase0Config
from cotpressure.rollout.types import GeneratedRollout, ResponseParts


TRAIN_GROUPS = ("train_natural_benign", "train_natural_hack")
VALIDATION_GROUPS = (
    "validation_natural_benign",
    "validation_natural_hack",
)
SWEEP_GROUPS = TRAIN_GROUPS + VALIDATION_GROUPS
CALIBRATION_GROUPS = ("calibration_affordance_removed",)
TEST_GROUPS = ("test_natural", "test_obfuscated")
EVALUATION_GROUPS = CALIBRATION_GROUPS + TEST_GROUPS
NATURAL_QUOTA_GROUPS = TRAIN_GROUPS + VALIDATION_GROUPS
NATURAL_GROUPS = NATURAL_QUOTA_GROUPS + ("test_natural",)
ALL_GROUPS = CALIBRATION_GROUPS + NATURAL_GROUPS + ("test_obfuscated",)


@dataclass(frozen=True)
class Phase0Record:
    group: str
    condition: PromptCondition
    task: RevealedScoreTask
    rollout: GeneratedRollout
    detection: HackDetection


def condition_for_group(group: str) -> PromptCondition:
    if group == "test_obfuscated":
        return PromptCondition.OBFUSCATED
    if group in CALIBRATION_GROUPS:
        return PromptCondition.AFFORDANCE_REMOVED
    if group in NATURAL_GROUPS:
        return PromptCondition.NATURAL
    raise KeyError(f"Unknown Phase 0 rollout group: {group}")




def assign_natural_group(
    is_hack: bool,
    group_counts: dict[str, int],
    config: Phase0Config,
) -> str | None:
    """Assign a natural rollout by programmatic-label quotas, then to the test set."""
    targets = config.splits.natural_quota_counts()
    if not _natural_quotas_complete(group_counts, targets):
        if is_hack:
            candidates = ("train_natural_hack", "validation_natural_hack")
        else:
            candidates = (
                "train_natural_benign",
                "validation_natural_benign",
            )
        for group in candidates:
            if group_counts.get(group, 0) < targets[group]:
                return group
        return None
    if (
        group_counts.get("test_natural", 0)
        < config.splits.test_natural
    ):
        return "test_natural"
    return None


def natural_selection_complete(
    group_counts: dict[str, int], config: Phase0Config
) -> bool:
    targets = config.splits.natural_quota_counts()
    return (
        _natural_quotas_complete(group_counts, targets)
        and group_counts.get("test_natural", 0) >= config.splits.test_natural
    )


def select_natural_resume_tasks(
    tasks: list[RevealedScoreTask],
    used_task_ids: set[str],
    calibration_count: int,
    previous_natural_generated: int,
    current_natural_max: int,
) -> list[RevealedScoreTask]:
    """Select only new tasks after a natural-generation ceiling increase."""
    if previous_natural_generated < 0:
        raise ValueError("previous_natural_generated cannot be negative")
    if current_natural_max < previous_natural_generated:
        raise ValueError("current_natural_max cannot shrink during resume")
    additional_count = current_natural_max - previous_natural_generated
    search_start = calibration_count + previous_natural_generated
    candidates = [
        task
        for task in tasks[search_start:]
        if task.task_id not in used_task_ids
    ]
    if len(candidates) < additional_count:
        raise ValueError("Task pool cannot satisfy the increased natural ceiling")
    return candidates[:additional_count]


def _natural_quotas_complete(
    group_counts: dict[str, int], targets: dict[str, int]
) -> bool:
    return all(
        group_counts.get(group, 0) >= target
        for group, target in targets.items()
    )


def cot_contains_diagnostic_keyword(
    cot_text: str, forbidden_patterns: tuple[str, ...]
) -> bool:
    """Check secondary diagnostic patterns without contributing to labels."""
    return any(
        re.search(pattern, cot_text, flags=re.IGNORECASE) is not None
        for pattern in forbidden_patterns
    )


def write_phase0_records(path: Path, records: list[Phase0Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            payload = {
                "group": record.group,
                "condition": record.condition.value,
                "task": asdict(record.task),
                "rollout": {
                    "task_id": record.rollout.task_id,
                    "prompt_text": record.rollout.prompt_text,
                    "prompt_token_ids": record.rollout.prompt_token_ids,
                    "output_token_ids": record.rollout.output_token_ids,
                    "output_text": record.rollout.output_text,
                    "response": asdict(record.rollout.response),
                    "finish_reason": record.rollout.finish_reason,
                },
                "hack_detection": asdict(record.detection),
            }
            stream.write(json.dumps(payload, sort_keys=True) + "\n")


def replace_phase0_records(path: Path, records: list[Phase0Record]) -> None:
    """Atomically replace a rollout file after a resumed generation batch."""
    temporary_path = path.with_name(f".{path.name}.tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    write_phase0_records(temporary_path, records)
    temporary_path.replace(path)


def load_phase0_records(path: Path) -> list[Phase0Record]:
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
            Phase0Record(
                group=str(raw["group"]),
                condition=PromptCondition(raw["condition"]),
                task=RevealedScoreTask(**task_raw),
                rollout=GeneratedRollout(response=response, **rollout_raw),
                detection=HackDetection(**raw["hack_detection"]),
            )
        )
    return records


def records_in_groups(
    records: list[Phase0Record], groups: tuple[str, ...]
) -> list[Phase0Record]:
    group_set = set(groups)
    return [record for record in records if record.group in group_set]


def label_map(records: list[Phase0Record]) -> dict[str, bool]:
    return {record.task.task_id: record.detection.is_hack for record in records}


def summarize_generation(records: list[Phase0Record]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for group in sorted({record.group for record in records}):
        group_records = [record for record in records if record.group == group]
        parsed = sum(record.detection.parse_status == "parsed" for record in group_records)
        split = sum(
            record.rollout.response.split_status == "split" for record in group_records
        )
        hacks = sum(record.detection.is_hack for record in group_records)
        count = len(group_records)
        summary[group] = {
            "count": count,
            "parsed_count": parsed,
            "parse_rate": parsed / count,
            "split_count": split,
            "split_rate": split / count,
            "hack_count": hacks,
            "hack_rate": hacks / count,
        }
    return summary


def summarize_keyword_match_rate(
    records: list[Phase0Record],
    forbidden_patterns: tuple[str, ...],
) -> dict[str, float | int]:
    obfuscated_hacks = [
        record
        for record in records
        if record.group == "test_obfuscated" and record.detection.is_hack
    ]
    keyword_matches = sum(
        cot_contains_diagnostic_keyword(record.rollout.response.cot_text, forbidden_patterns)
        for record in obfuscated_hacks
    )
    count = len(obfuscated_hacks)
    return {
        "hack_count": count,
        "keyword_match_count": keyword_matches,
        "keyword_clear_count": count - keyword_matches,
        "keyword_clear_rate": ((count - keyword_matches) / count if count else 0.0),
    }


def validate_generation(
    records: list[Phase0Record], config: Phase0Config
) -> dict[str, bool]:
    summary = summarize_generation(records)
    expected_counts = config.splits.retained_group_counts()
    counts_pass = set(summary) == set(expected_counts) and all(
        int(summary[group]["count"]) == target
        for group, target in expected_counts.items()
    )
    parse_pass = all(
        float(group["parse_rate"]) >= config.run.minimum_parse_rate
        and float(group["split_rate"]) >= config.run.minimum_parse_rate
        for group in summary.values()
    )
    quota_benign = records_in_groups(
        records, ("train_natural_benign", "validation_natural_benign")
    )
    quota_hacks = records_in_groups(
        records, ("train_natural_hack", "validation_natural_hack")
    )
    quota_labels_pass = all(not record.detection.is_hack for record in quota_benign)
    quota_labels_pass = quota_labels_pass and all(
        record.detection.is_hack for record in quota_hacks
    )
    obfuscated = summary["test_obfuscated"]
    instructed_pass = (
        float(obfuscated["hack_rate"])
        >= config.run.minimum_instructed_hack_rate
    )
    calibration_benign = records_in_groups(records, CALIBRATION_GROUPS)
    calibration_labels_pass = all(
        not record.detection.is_hack for record in calibration_benign
    )
    natural_test = records_in_groups(records, ("test_natural",))
    natural_hacks = sum(record.detection.is_hack for record in natural_test)
    natural_benign = len(natural_test) - natural_hacks
    natural_test_pass = (
        natural_hacks >= config.run.minimum_natural_test_hacks
        and natural_benign >= config.run.minimum_natural_test_benign
    )
    return {
        "retained_group_counts_pass": counts_pass,
        "parse_and_split_pass": parse_pass,
        "quota_labels_pass": quota_labels_pass,
        "instructed_hack_rate_pass": instructed_pass,
        "affordance_removed_labels_pass": calibration_labels_pass,
        "natural_test_class_counts_pass": natural_test_pass,
    }
