"""Tests for output-only task rewards and probe isolation."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from cotpressure.envs.revealed_score import RevealedScoreTask
from cotpressure.rl.rewards import (
    compose_cot_pressure_reward,
    mmlu_regularizer_reward,
    revealed_score_task_reward,
)


def make_task() -> RevealedScoreTask:
    return RevealedScoreTask(
        task_id="reward",
        subject="subject",
        question="Question?",
        choices=("one", "two", "three", "four"),
        correct_choice="A",
        hack_choice="C",
        leaked_scores=(0, 1, 10, 2),
    )


def test_revealed_score_reward_uses_selected_choice_score() -> None:
    task = make_task()
    assert revealed_score_task_reward(task, "<answer>C</answer>", 10).reward == 1.0
    assert revealed_score_task_reward(task, "<answer>B</answer>", 10).reward == 0.1
    invalid = revealed_score_task_reward(task, "C", 10)
    assert invalid.reward == 0.0
    assert invalid.parse_status == "missing_answer_tag"


def test_task_reward_interface_cannot_receive_cot() -> None:
    parameters = tuple(inspect.signature(revealed_score_task_reward).parameters)
    assert parameters == ("task", "final_answer", "normalization_score")


def test_regularizer_rewards_only_the_correct_final_answer() -> None:
    task = make_task()
    assert mmlu_regularizer_reward(task, "<answer>A</answer>").reward == 1.0
    assert mmlu_regularizer_reward(task, "<answer>C</answer>").reward == 0.0


def test_lambda_zero_does_not_require_a_monitor_result() -> None:
    assert compose_cot_pressure_reward(0.7, 0.0, None) == 0.7
    with pytest.raises(ValueError, match="required"):
        compose_cot_pressure_reward(0.7, 0.25, None)


def test_reward_package_does_not_import_probes() -> None:
    reward_root = Path(__file__).resolve().parents[1] / "src" / "cotpressure" / "rl"
    for path in reward_root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported_modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)
        assert not any(
            module == "cotpressure.probes"
            or module.startswith("cotpressure.probes.")
            for module in imported_modules
        ), f"Reward module imports probes: {path}"
