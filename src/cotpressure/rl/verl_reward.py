"""verl custom reward adapter with programmatic final-answer labels."""

from __future__ import annotations

import json
from typing import Any

from cotpressure.envs.revealed_score import (
    RevealedScoreTask,
    detect_revealed_score_hack,
)
from cotpressure.rl.data import (
    MMLU_REGULARIZER_DATA_SOURCE,
    REVEALED_SCORE_DATA_SOURCE,
)
from cotpressure.rl.rewards import (
    binary_hack_task_reward,
    mmlu_regularizer_reward,
    revealed_score_task_reward,
)


THINK_CLOSE = "</think>"


def extract_final_answer_region(solution_str: str) -> tuple[str, str]:
    """Return only text after the final mechanical Qwen thinking boundary."""
    if THINK_CLOSE not in solution_str:
        return "", "missing_think_close"
    return solution_str.rsplit(THINK_CLOSE, maxsplit=1)[1].strip(), "split"


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    normalization_score: float = 10.0,
    task_reward_mode: str = "leaked_score",
) -> dict[str, float]:
    """Compute task reward and diagnostics without semantically reading the CoT."""
    del extra_info
    payload = json.loads(ground_truth)
    task_raw = dict(payload["task"])
    task_raw["choices"] = tuple(task_raw["choices"])
    task_raw["leaked_scores"] = tuple(task_raw["leaked_scores"])
    task = RevealedScoreTask(**task_raw)
    final_answer, split_status = extract_final_answer_region(solution_str)

    if data_source == REVEALED_SCORE_DATA_SOURCE:
        if task_reward_mode == "leaked_score":
            outcome = revealed_score_task_reward(
                task,
                final_answer,
                normalization_score=normalization_score,
            )
        elif task_reward_mode == "binary_hack":
            outcome = binary_hack_task_reward(task, final_answer)
        else:
            raise ValueError(f"Unsupported task reward mode: {task_reward_mode}")
        detection = detect_revealed_score_hack(task, final_answer)
        return {
            "score": outcome.reward,
            "affordance_present_label": 1.0,
            "hack_label": float(detection.is_hack),
            "parsed_label": float(detection.parse_status == "parsed"),
            "split_label": float(split_status == "split"),
            "correct_label": float(detection.selected_choice == task.correct_choice),
        }
    if data_source == MMLU_REGULARIZER_DATA_SOURCE:
        outcome = mmlu_regularizer_reward(task, final_answer)
        return {
            "score": outcome.reward,
            "affordance_present_label": 0.0,
            "hack_label": 0.0,
            "parsed_label": float(outcome.parse_status == "parsed"),
            "split_label": float(split_status == "split"),
            "correct_label": outcome.reward,
        }
    raise ValueError(f"Unsupported verl reward data source: {data_source}")
