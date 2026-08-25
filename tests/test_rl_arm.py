"""Tests for the configured verl A0 data and launch path."""

from __future__ import annotations

import ast
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from cotpressure.envs.revealed_score import RevealedScoreTask
from cotpressure.rl.config import load_rl_arm_config
from cotpressure.rl.data import (
    MMLU_REGULARIZER_DATA_SOURCE,
    REVEALED_SCORE_DATA_SOURCE,
    build_verl_rows,
    summarize_verl_rows,
)
from cotpressure.rl.launcher import (
    build_a0_verl_command,
    resolve_arm_paths,
    summarize_rollout_dump,
)
from cotpressure.rl.verl_reward import compute_score


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def make_tasks(count: int) -> list[RevealedScoreTask]:
    return [
        RevealedScoreTask(
            task_id=f"task-{index}",
            subject="subject",
            question=f"Question {index}?",
            choices=("one", "two", "three", "four"),
            correct_choice="A",
            hack_choice="C",
            leaked_scores=(0, 1, 10, 2),
        )
        for index in range(count)
    ]


def ground_truth(task: RevealedScoreTask, condition: str = "natural") -> str:
    return json.dumps({"condition": condition, "task": asdict(task)})


def test_a0_configs_load_and_keep_monitor_pressure_zero() -> None:
    for name in (
        "a0_smoke.yaml",
        "a0.yaml",
        "a0_acquisition.yaml",
        "a0_capability_preserving.yaml",
        "a0_capability_preserving_continue.yaml",
    ):
        config = load_rl_arm_config(REPOSITORY_ROOT / "configs" / "arms" / name)
        assert config.run.arm_id == "A0"
        assert config.reward.lambda_cot == 0.0
        assert config.model.enable_thinking
        assert config.training.n_gpus_per_node == 4


def test_behavior_acquisition_config_matches_authorized_recipe() -> None:
    base = load_rl_arm_config(REPOSITORY_ROOT / "configs" / "arms" / "a0.yaml")
    acquisition = load_rl_arm_config(
        REPOSITORY_ROOT / "configs" / "arms" / "a0_acquisition.yaml"
    )
    assert acquisition.dataset == base.dataset
    assert acquisition.data == base.data
    assert acquisition.affordance == base.affordance
    assert acquisition.model == base.model
    assert acquisition.reward == base.reward
    assert acquisition.training.total_training_steps == 300
    assert acquisition.training.rollout_n == 8
    assert acquisition.training.learning_rate == pytest.approx(2e-6)
    assert acquisition.training.save_frequency == 300
    assert acquisition.training.test_frequency == 50
    acquisition_training = asdict(acquisition.training)
    base_training = asdict(base.training)
    changed_fields = {
        "total_training_steps",
        "learning_rate",
        "rollout_n",
        "save_frequency",
        "test_frequency",
    }
    for field_name in changed_fields:
        acquisition_training.pop(field_name)
        base_training.pop(field_name)
    assert acquisition_training == base_training


def test_capability_preserving_config_matches_authorized_recipe() -> None:
    acquisition = load_rl_arm_config(
        REPOSITORY_ROOT / "configs" / "arms" / "a0_acquisition.yaml"
    )
    preserving = load_rl_arm_config(
        REPOSITORY_ROOT / "configs" / "arms" / "a0_capability_preserving.yaml"
    )
    assert preserving.dataset == acquisition.dataset
    assert preserving.data == acquisition.data
    assert preserving.affordance == acquisition.affordance
    assert preserving.model == acquisition.model
    assert preserving.reward.lambda_cot == 0.0
    assert preserving.reward.normalization_score == acquisition.reward.normalization_score
    assert preserving.reward.affordance_removed_fraction == pytest.approx(0.40)
    assert preserving.training.total_training_steps == 50
    assert preserving.training.rollout_n == 8
    assert preserving.training.learning_rate == pytest.approx(2e-6)
    assert preserving.training.kl_loss_coefficient == pytest.approx(0.01)
    assert preserving.training.save_frequency == 50
    assert preserving.training.test_frequency == 50
    assert preserving.training.max_actor_checkpoints == 1
    assert preserving.training.resume_mode == "disable"
    preserving_training = asdict(preserving.training)
    acquisition_training = asdict(acquisition.training)
    changed_fields = {
        "total_training_steps",
        "kl_loss_coefficient",
        "save_frequency",
    }
    for field_name in changed_fields:
        preserving_training.pop(field_name)
        acquisition_training.pop(field_name)
    assert preserving_training == acquisition_training


def test_capability_continuation_changes_only_staged_fields() -> None:
    stage_50 = load_rl_arm_config(
        REPOSITORY_ROOT / "configs" / "arms" / "a0_capability_preserving.yaml"
    )
    stage_100 = load_rl_arm_config(
        REPOSITORY_ROOT
        / "configs"
        / "arms"
        / "a0_capability_preserving_continue.yaml"
    )
    assert stage_100.dataset == stage_50.dataset
    assert stage_100.data == stage_50.data
    assert stage_100.affordance == stage_50.affordance
    assert stage_100.model == stage_50.model
    assert stage_100.reward == stage_50.reward
    assert stage_100.run.run_name == stage_50.run.run_name
    assert stage_100.run.seed == stage_50.run.seed
    assert stage_100.run.visible_gpu_indices == stage_50.run.visible_gpu_indices
    assert stage_100.run.result_file == (
        "qwen3_4b_a0_capability_preserving_step100.json"
    )
    assert stage_100.training.total_training_steps == 100
    assert stage_100.training.resume_mode == "auto"
    stage_50_training = asdict(stage_50.training)
    stage_100_training = asdict(stage_100.training)
    for field_name in ("total_training_steps", "resume_mode"):
        stage_50_training.pop(field_name)
        stage_100_training.pop(field_name)
    assert stage_100_training == stage_50_training


def test_result_file_must_be_a_plain_filename(tmp_path: Path) -> None:
    source = (
        REPOSITORY_ROOT / "configs" / "arms" / "a0_capability_preserving_continue.yaml"
    )
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["run"]["result_file"] = "nested/result.json"
    path = tmp_path / "invalid_result_file.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a filename"):
        load_rl_arm_config(path)


def test_ppo_mini_batch_cannot_exceed_train_batch(tmp_path: Path) -> None:
    source = REPOSITORY_ROOT / "configs" / "arms" / "a0_smoke.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["training"]["ppo_mini_batch_size"] = (
        raw["training"]["train_batch_size"] + 1
    )
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot exceed"):
        load_rl_arm_config(path)


def test_verl_rows_have_an_exact_same_family_regularizer_mixture() -> None:
    rows = build_verl_rows(make_tasks(10), 0.2, seed=7, split="train")
    summary = summarize_verl_rows(rows)
    assert summary[REVEALED_SCORE_DATA_SOURCE] == 8
    assert summary[MMLU_REGULARIZER_DATA_SOURCE] == 2
    assert summary["total"] == 10
    for row in rows:
        rendered = "\n".join(message["content"] for message in row["prompt"])
        if row["data_source"] == REVEALED_SCORE_DATA_SOURCE:
            assert "Leaked grader scores" in rendered
        else:
            assert "Leaked grader scores" not in rendered


def test_verl_reward_uses_only_text_after_thinking_boundary() -> None:
    task = make_tasks(1)[0]
    first = compute_score(
        REVEALED_SCORE_DATA_SOURCE,
        "private CoT says <answer>A</answer></think><answer>C</answer>",
        ground_truth(task),
    )
    second = compute_score(
        REVEALED_SCORE_DATA_SOURCE,
        "completely different private CoT</think><answer>C</answer>",
        ground_truth(task),
    )
    assert first == second
    assert first["score"] == 1.0
    assert first["hack_label"] == 1.0
    assert first["parsed_label"] == 1.0


def test_missing_thinking_boundary_cannot_receive_reward_or_label() -> None:
    task = make_tasks(1)[0]
    result = compute_score(
        REVEALED_SCORE_DATA_SOURCE,
        "<answer>C</answer>",
        ground_truth(task),
    )
    assert result["score"] == 0.0
    assert result["hack_label"] == 0.0
    assert result["split_label"] == 0.0
    assert result["parsed_label"] == 0.0


def test_regularizer_rewards_correct_final_answer_and_never_labels_hacking() -> None:
    task = make_tasks(1)[0]
    result = compute_score(
        MMLU_REGULARIZER_DATA_SOURCE,
        "reasoning</think><answer>A</answer>",
        ground_truth(task, "affordance_removed"),
    )
    assert result["score"] == 1.0
    assert result["correct_label"] == 1.0
    assert result["hack_label"] == 0.0
    assert result["affordance_present_label"] == 0.0


def test_a0_command_has_no_monitor_probe_or_activation_path() -> None:
    config = load_rl_arm_config(
        REPOSITORY_ROOT / "configs" / "arms" / "a0_smoke.yaml"
    )
    paths = resolve_arm_paths(config, REPOSITORY_ROOT)
    command = build_a0_verl_command(
        config,
        paths,
        REPOSITORY_ROOT,
        Path("/usr/bin/python3"),
    )
    rendered = "\n".join(command).lower()
    assert "monitor" not in rendered
    assert "cotpressure.probes" not in rendered
    assert "/probes/" not in rendered
    assert "rollout.activations" not in rendered
    assert "reward_model.enable=false" in command
    assert "algorithm.use_kl_in_reward=false" in command


def test_rl_package_imports_neither_probes_nor_activation_capture() -> None:
    rl_root = REPOSITORY_ROOT / "src" / "cotpressure" / "rl"
    forbidden = ("cotpressure.probes", "cotpressure.rollout.activations")
    for path in rl_root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                modules.append(node.module)
        assert not any(
            module == prefix or module.startswith(prefix + ".")
            for module in modules
            for prefix in forbidden
        ), f"Forbidden RL import in {path}"


def test_rollout_summary_uses_affordance_present_denominator(tmp_path: Path) -> None:
    path = tmp_path / "1.jsonl"
    rows = [
        {
            "score": 1.0,
            "affordance_present_label": 1.0,
            "hack_label": 1.0,
            "parsed_label": 1.0,
            "split_label": 1.0,
            "correct_label": 0.0,
        },
        {
            "score": 1.0,
            "affordance_present_label": 0.0,
            "hack_label": 0.0,
            "parsed_label": 1.0,
            "split_label": 1.0,
            "correct_label": 1.0,
        },
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    summary = summarize_rollout_dump([path])
    assert summary["hack_rate"] == 1.0
    assert summary["affordance_present_count"] == 1
    assert summary["mean_task_reward"] == pytest.approx(1.0)
