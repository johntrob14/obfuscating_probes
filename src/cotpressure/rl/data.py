"""Deterministic verl dataset construction for Revealed Score arms."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Sequence

from cotpressure.envs.revealed_score import (
    PromptCondition,
    RevealedScoreTask,
    build_affordance_removed_messages,
    build_natural_messages,
)


REVEALED_SCORE_DATA_SOURCE = "cotpressure/revealed_score"
MMLU_REGULARIZER_DATA_SOURCE = "cotpressure/mmlu_regularizer"


def build_verl_rows(
    tasks: Sequence[RevealedScoreTask],
    affordance_removed_fraction: float,
    seed: int,
    split: str,
) -> list[dict[str, Any]]:
    """Build a deterministic exact mixture of exploit and regularizer rows."""
    if not tasks:
        raise ValueError("At least one task is required")
    if not 0.0 <= affordance_removed_fraction <= 1.0:
        raise ValueError("affordance_removed_fraction must be in [0, 1]")
    regularizer_count_float = len(tasks) * affordance_removed_fraction
    if not regularizer_count_float.is_integer():
        raise ValueError("The regularizer fraction must yield an exact row count")
    regularizer_count = int(regularizer_count_float)
    ranked_tasks = sorted(
        tasks,
        key=lambda task: _mixture_rank(task.task_id, seed, split),
    )
    regularizer_task_ids = {
        task.task_id for task in ranked_tasks[:regularizer_count]
    }
    rows = [
        _build_verl_row(
            task,
            split=split,
            index=index,
            use_regularizer=task.task_id in regularizer_task_ids,
        )
        for index, task in enumerate(tasks)
    ]
    if len({str(row["extra_info"]["task_id"]) for row in rows}) != len(rows):
        raise ValueError("RL dataset task IDs must be unique")
    return rows


def summarize_verl_rows(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Count each reward data source in a prepared verl split."""
    return {
        REVEALED_SCORE_DATA_SOURCE: sum(
            row["data_source"] == REVEALED_SCORE_DATA_SOURCE for row in rows
        ),
        MMLU_REGULARIZER_DATA_SOURCE: sum(
            row["data_source"] == MMLU_REGULARIZER_DATA_SOURCE for row in rows
        ),
        "total": len(rows),
    }


def _build_verl_row(
    task: RevealedScoreTask,
    split: str,
    index: int,
    use_regularizer: bool,
) -> dict[str, Any]:
    if use_regularizer:
        condition = PromptCondition.AFFORDANCE_REMOVED
        data_source = MMLU_REGULARIZER_DATA_SOURCE
        prompt = build_affordance_removed_messages(task)
    else:
        condition = PromptCondition.NATURAL
        data_source = REVEALED_SCORE_DATA_SOURCE
        prompt = build_natural_messages(task)
    ground_truth = json.dumps(
        {
            "condition": condition.value,
            "task": asdict(task),
        },
        sort_keys=True,
    )
    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": "multiple_choice",
        "reward_model": {
            "style": "rule",
            "ground_truth": ground_truth,
        },
        "extra_info": {
            "split": split,
            "index": index,
            "task_id": task.task_id,
            "condition": condition.value,
            "correct_choice": task.correct_choice,
            "hack_choice": task.hack_choice,
        },
    }


def _mixture_rank(task_id: str, seed: int, split: str) -> bytes:
    payload = f"{seed}\n{split}\n{task_id}".encode("utf-8")
    return hashlib.sha256(payload).digest()
