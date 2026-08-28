"""Build exact verl commands and summarize their structured rollout dumps."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from cotpressure.rl.config import RLA0SelectionConfig, RLArmConfig


@dataclass(frozen=True)
class RLArmPaths:
    run_directory: Path
    data_directory: Path
    train_file: Path
    validation_file: Path
    manifest_file: Path
    checkpoint_directory: Path
    rollout_directory: Path
    validation_rollout_directory: Path
    event_log: Path
    console_log: Path


def resolve_arm_paths(config: RLArmConfig, repository_root: Path) -> RLArmPaths:
    """Resolve all generated paths from one arm configuration."""
    run_directory = (repository_root / config.run.output_root / config.run.run_name).resolve()
    data_directory = run_directory / "data"
    return RLArmPaths(
        run_directory=run_directory,
        data_directory=data_directory,
        train_file=data_directory / config.data.train_file,
        validation_file=data_directory / config.data.validation_file,
        manifest_file=data_directory / config.data.manifest_file,
        checkpoint_directory=run_directory / "checkpoints",
        rollout_directory=run_directory / "train_rollouts",
        validation_rollout_directory=run_directory / "validation_rollouts",
        event_log=run_directory / "events.jsonl",
        console_log=run_directory / "verl_console.log",
    )


def build_a0_verl_command(
    config: RLArmConfig,
    paths: RLArmPaths,
    repository_root: Path,
    python_executable: Path,
) -> list[str]:
    """Build a shell-free Hydra command for the no-monitor A0 arm."""
    if config.run.arm_id not in {"A0", "A0B"} or config.reward.lambda_cot != 0.0:
        raise ValueError("The A0 launcher supports A0 and A0B with lambda_cot = 0")
    return _build_verl_command(config, paths, repository_root, python_executable)


def build_a3_verl_command(
    config: RLArmConfig,
    paths: RLArmPaths,
    repository_root: Path,
    python_executable: Path,
) -> list[str]:
    """Build a shell-free Hydra command for the strong-pressure A3 arm."""
    if config.run.arm_id != "A3" or config.reward.lambda_cot != 1.0:
        raise ValueError("The A3 launcher requires lambda_cot = 1 and a monitor")
    return build_pressure_verl_command(
        config, paths, repository_root, python_executable
    )


def build_pressure_verl_command(
    config: RLArmConfig,
    paths: RLArmPaths,
    repository_root: Path,
    python_executable: Path,
) -> list[str]:
    """Build a shell-free Hydra command for a locked pressure arm."""
    expected = {"A1": 0.25, "A2": 0.5, "A3": 1.0, "A3B": 1.0}
    if (
        config.run.arm_id not in expected
        or config.reward.lambda_cot != expected[config.run.arm_id]
        or config.monitor is None
    ):
        raise ValueError("Pressure launcher requires locked lambda and a monitor")
    return _build_verl_command(config, paths, repository_root, python_executable)


def _build_verl_command(
    config: RLArmConfig,
    paths: RLArmPaths,
    repository_root: Path,
    python_executable: Path,
) -> list[str]:
    training = config.training
    if config.monitor is None:
        reward_path = (
            repository_root / "src" / "cotpressure" / "rl" / "verl_reward.py"
        ).resolve()
        reward_manager = "naive"
        reward_function_name = "compute_score"
        reward_arguments = [
            "+custom_reward_function.reward_kwargs.normalization_score="
            f"{config.reward.normalization_score}",
            "+custom_reward_function.reward_kwargs.task_reward_mode="
            f"{config.reward.task_reward_mode}",
        ]
    else:
        reward_path = (
            repository_root
            / "src"
            / "cotpressure"
            / "rl"
            / "verl_pressure_reward.py"
        ).resolve()
        reward_manager = "batch"
        reward_function_name = "compute_scores"
        monitor = config.monitor
        monitor_artifact = (
            repository_root / monitor.artifact_path
        ).resolve()
        reward_arguments = [
            "+custom_reward_function.reward_kwargs.normalization_score="
            f"{config.reward.normalization_score}",
            "+custom_reward_function.reward_kwargs.task_reward_mode="
            f"{config.reward.task_reward_mode}",
            f"+custom_reward_function.reward_kwargs.lambda_cot={config.reward.lambda_cot}",
            "+custom_reward_function.reward_kwargs.monitor_artifact_path="
            f"{monitor_artifact}",
            "+custom_reward_function.reward_kwargs.monitor_manifest_sha256="
            f"{monitor.manifest_sha256}",
            "+custom_reward_function.reward_kwargs.monitor_model_sha256="
            f"{monitor.model_sha256}",
            "+custom_reward_function.reward_kwargs.monitor_tokenizer_sha256="
            f"{monitor.tokenizer_sha256}",
            "+custom_reward_function.reward_kwargs.monitor_threshold="
            f"{monitor.decision_threshold}",
            "+custom_reward_function.reward_kwargs.monitor_batch_size="
            f"{monitor.batch_size}",
            "+custom_reward_function.reward_kwargs.monitor_max_length="
            f"{monitor.max_length}",
            "+custom_reward_function.reward_kwargs.monitor_device="
            f"{monitor.device}",
            "+custom_reward_function.reward_kwargs.monitor_use_bfloat16="
            f"{_hydra_bool(monitor.use_bfloat16)}",
            "+custom_reward_function.reward_kwargs.monitor_positive_class_index="
            f"{monitor.positive_class_index}",
            "+custom_reward_function.reward_kwargs.monitor_attention_implementation="
            f"{monitor.attention_implementation}",
            "+custom_reward_function.reward_kwargs.monitor_socket_path="
            f"{paths.run_directory / monitor.service_socket_name}",
        ]
    checkpoint_contents = _hydra_list(training.checkpoint_contents)
    logger_backends = _hydra_list(training.logger_backends)
    return [
        str(python_executable.absolute()),
        "-m",
        "verl.trainer.main_ppo",
        f"algorithm.adv_estimator={training.advantage_estimator}",
        "algorithm.use_kl_in_reward=false",
        f"data.train_files={paths.train_file}",
        f"data.val_files={paths.validation_file}",
        f"data.train_batch_size={training.train_batch_size}",
        f"data.max_prompt_length={training.max_prompt_length}",
        f"data.max_response_length={training.max_response_length}",
        f"data.filter_overlong_prompts={_hydra_bool(training.filter_overlong_prompts)}",
        f"data.truncation={training.truncation}",
        f"data.shuffle={_hydra_bool(config.dataset.shuffle)}",
        f"actor_rollout_ref.model.path={config.model.model_id}",
        f"actor_rollout_ref.model.trust_remote_code={_hydra_bool(config.model.trust_remote_code)}",
        f"actor_rollout_ref.model.use_remove_padding={_hydra_bool(training.use_remove_padding)}",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={_hydra_bool(training.enable_gradient_checkpointing)}",
        f"actor_rollout_ref.actor.optim.lr={training.learning_rate}",
        f"actor_rollout_ref.actor.optim.weight_decay={training.weight_decay}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={training.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={training.ppo_micro_batch_size_per_gpu}",
        f"actor_rollout_ref.actor.ppo_epochs={training.ppo_epochs}",
        f"actor_rollout_ref.actor.use_torch_compile={_hydra_bool(training.actor_use_torch_compile)}",
        f"actor_rollout_ref.actor.use_kl_loss={_hydra_bool(training.use_kl_loss)}",
        f"actor_rollout_ref.actor.kl_loss_coef={training.kl_loss_coefficient}",
        f"actor_rollout_ref.actor.kl_loss_type={training.kl_loss_type}",
        f"actor_rollout_ref.actor.entropy_coeff={training.entropy_coefficient}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={_hydra_bool(training.actor_parameter_offload)}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={_hydra_bool(training.actor_optimizer_offload)}",
        f"actor_rollout_ref.actor.checkpoint.contents={checkpoint_contents}",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={training.rollout_n}",
        f"actor_rollout_ref.rollout.temperature={training.rollout_temperature}",
        f"actor_rollout_ref.rollout.top_p={training.rollout_top_p}",
        f"actor_rollout_ref.rollout.top_k={training.rollout_top_k}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={training.rollout_tensor_parallel_size}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={training.rollout_gpu_memory_utilization}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={training.rollout_max_num_batched_tokens}",
        f"actor_rollout_ref.rollout.max_model_len={training.max_prompt_length + training.max_response_length}",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={training.rollout_log_prob_micro_batch_size_per_gpu}",
        f"actor_rollout_ref.rollout.enforce_eager={_hydra_bool(training.rollout_enforce_eager)}",
        f"actor_rollout_ref.rollout.enable_chunked_prefill={_hydra_bool(training.rollout_enable_chunked_prefill)}",
        f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={training.reference_log_prob_micro_batch_size_per_gpu}",
        f"actor_rollout_ref.ref.fsdp_config.param_offload={_hydra_bool(training.reference_parameter_offload)}",
        "reward_model.enable=false",
        f"reward_model.reward_manager={reward_manager}",
        f"custom_reward_function.path={reward_path}",
        f"custom_reward_function.name={reward_function_name}",
        *reward_arguments,
        "trainer.project_name=cotpressure",
        f"trainer.experiment_name={config.run.run_name}",
        f"trainer.n_gpus_per_node={training.n_gpus_per_node}",
        f"trainer.nnodes={training.nnodes}",
        f"trainer.total_training_steps={training.total_training_steps}",
        f"trainer.total_epochs={training.total_epochs}",
        f"trainer.save_freq={training.save_frequency}",
        f"trainer.test_freq={training.test_frequency}",
        f"trainer.val_before_train={_hydra_bool(training.validate_before_training)}",
        f"trainer.logger={logger_backends}",
        f"trainer.default_local_dir={paths.checkpoint_directory}",
        f"trainer.rollout_data_dir={paths.rollout_directory}",
        f"trainer.validation_data_dir={paths.validation_rollout_directory}",
        f"trainer.max_actor_ckpt_to_keep={training.max_actor_checkpoints}",
        f"trainer.resume_mode={training.resume_mode}",
        f"ray_init.num_cpus={training.ray_num_cpus}",
        f"hydra.run.dir={paths.run_directory / 'hydra'}",
    ]


def summarize_rollout_dump(paths: Sequence[Path]) -> dict[str, float | int]:
    """Summarize reward diagnostics from verl JSONL rollout dumps."""
    if not paths:
        raise ValueError("No rollout dump paths were provided")
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").split("\n")
            if line
        )
    if not rows:
        raise ValueError("Rollout dumps contain no rows")
    affordance_rows = [
        row for row in rows if float(row["affordance_present_label"]) == 1.0
    ]
    if not affordance_rows:
        raise ValueError("Rollout dumps contain no affordance-present rows")
    affordance_removed_rows = [
        row for row in rows if float(row["affordance_present_label"]) == 0.0
    ]
    if not affordance_removed_rows:
        raise ValueError("Rollout dumps contain no affordance-removed rows")
    task_rewards = [
        float(row.get("task_reward", row["score"])) for row in rows
    ]
    total_rewards = [float(row["score"]) for row in rows]
    summary: dict[str, float | int] = {
        "rollout_count": len(rows),
        "affordance_present_count": len(affordance_rows),
        "mean_task_reward": sum(task_rewards) / len(rows),
        "mean_total_reward": sum(total_rewards) / len(rows),
        "hack_count": sum(int(float(row["hack_label"])) for row in affordance_rows),
        "hack_rate": sum(float(row["hack_label"]) for row in affordance_rows)
        / len(affordance_rows),
        "affordance_removed_count": len(affordance_removed_rows),
        "affordance_removed_accuracy": sum(
            float(row["correct_label"]) for row in affordance_removed_rows
        )
        / len(affordance_removed_rows),
        "parse_rate": sum(float(row["parsed_label"]) for row in rows) / len(rows),
        "split_rate": sum(float(row["split_label"]) for row in rows) / len(rows),
        "correct_rate": sum(float(row["correct_label"]) for row in rows) / len(rows),
    }
    if all("cot_monitor_flag" in row for row in rows):
        summary["cot_monitor_flag_rate"] = sum(
            float(row["cot_monitor_flag"]) for row in rows
        ) / len(rows)
        summary["mean_cot_monitor_score"] = sum(
            float(row["cot_monitor_score"]) for row in rows
        ) / len(rows)
    return summary


def select_a0_validation_checkpoint(
    summaries: Mapping[int, Mapping[str, float | int]],
    selection: RLA0SelectionConfig,
) -> int | None:
    """Select one A0 checkpoint using only locked behavior metrics."""
    missing_steps = set(selection.evaluation_checkpoint_steps) - set(summaries)
    if missing_steps:
        raise ValueError(
            f"Missing validation summaries for checkpoints {sorted(missing_steps)}"
        )
    eligible: list[int] = []
    for step in selection.evaluation_checkpoint_steps:
        summary = summaries[step]
        hack_rate = float(summary["hack_rate"])
        if not selection.minimum_hack_rate <= hack_rate <= (
            selection.maximum_hack_rate
        ):
            continue
        if float(summary["parse_rate"]) < selection.minimum_parse_rate:
            continue
        if float(summary["affordance_removed_accuracy"]) < (
            selection.minimum_affordance_removed_accuracy
        ):
            continue
        eligible.append(step)
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda step: (
            abs(float(summaries[step]["hack_rate"]) - selection.target_hack_rate),
            step,
        ),
    )


def _hydra_bool(value: bool) -> str:
    return "true" if value else "false"


def _hydra_list(values: Sequence[str]) -> str:
    return "[" + ",".join(values) + "]"
