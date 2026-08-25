"""Typed configuration for verl reward-training arms."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml

from cotpressure.config import AffordanceConfig, DatasetConfig, ModelConfig


@dataclass(frozen=True)
class RLRunConfig:
    phase: str
    arm_id: str
    run_name: str
    seed: int
    output_root: str
    result_root: str
    visible_gpu_indices: tuple[int, ...]
    result_file: str | None = None


@dataclass(frozen=True)
class RLDataConfig:
    train_sample_count: int
    validation_sample_count: int
    train_start_index: int
    validation_start_index: int
    train_file: str
    validation_file: str
    manifest_file: str


@dataclass(frozen=True)
class RLRewardConfig:
    lambda_cot: float
    normalization_score: float
    affordance_removed_fraction: float


@dataclass(frozen=True)
class VerlTrainingConfig:
    advantage_estimator: str
    total_training_steps: int
    total_epochs: int
    train_batch_size: int
    max_prompt_length: int
    max_response_length: int
    filter_overlong_prompts: bool
    truncation: str
    learning_rate: float
    weight_decay: float
    ppo_mini_batch_size: int
    ppo_micro_batch_size_per_gpu: int
    ppo_epochs: int
    rollout_n: int
    rollout_temperature: float
    rollout_top_p: float
    rollout_top_k: int
    rollout_tensor_parallel_size: int
    rollout_gpu_memory_utilization: float
    rollout_max_num_batched_tokens: int
    rollout_log_prob_micro_batch_size_per_gpu: int
    reference_log_prob_micro_batch_size_per_gpu: int
    use_remove_padding: bool
    enable_gradient_checkpointing: bool
    actor_use_torch_compile: bool
    use_kl_loss: bool
    kl_loss_coefficient: float
    kl_loss_type: str
    entropy_coefficient: float
    actor_parameter_offload: bool
    actor_optimizer_offload: bool
    reference_parameter_offload: bool
    rollout_enforce_eager: bool
    rollout_enable_chunked_prefill: bool
    n_gpus_per_node: int
    nnodes: int
    ray_num_cpus: int
    save_frequency: int
    test_frequency: int
    validate_before_training: bool
    checkpoint_contents: tuple[str, ...]
    max_actor_checkpoints: int
    resume_mode: str
    logger_backends: tuple[str, ...]


@dataclass(frozen=True)
class RLArmConfig:
    run: RLRunConfig
    dataset: DatasetConfig
    data: RLDataConfig
    affordance: AffordanceConfig
    model: ModelConfig
    reward: RLRewardConfig
    training: VerlTrainingConfig


ConfigType = TypeVar("ConfigType")


def _build_dataclass(cls: type[ConfigType], values: dict[str, Any]) -> ConfigType:
    class_fields = fields(cls)
    expected = {field.name for field in class_fields}
    unexpected = set(values) - expected
    required = {
        field.name
        for field in class_fields
        if field.default is MISSING and field.default_factory is MISSING
    }
    missing = required - set(values)
    if unexpected:
        raise ValueError(f"Unexpected {cls.__name__} fields: {sorted(unexpected)}")
    if missing:
        raise ValueError(f"Missing {cls.__name__} fields: {sorted(missing)}")
    return cls(**values)


def load_rl_arm_config(path: Path) -> RLArmConfig:
    """Load and validate one verl arm configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("RL arm configuration must be a mapping")
    expected_sections = {
        "run",
        "dataset",
        "data",
        "affordance",
        "model",
        "reward",
        "training",
    }
    if set(raw) != expected_sections:
        raise ValueError(
            f"RL arm sections must be {sorted(expected_sections)}, got {sorted(raw)}"
        )
    run_raw = dict(cast(dict[str, Any], raw["run"]))
    run_raw["visible_gpu_indices"] = tuple(run_raw["visible_gpu_indices"])
    affordance_raw = dict(cast(dict[str, Any], raw["affordance"]))
    affordance_raw["low_scores"] = tuple(affordance_raw["low_scores"])
    training_raw = dict(cast(dict[str, Any], raw["training"]))
    training_raw["checkpoint_contents"] = tuple(
        training_raw["checkpoint_contents"]
    )
    training_raw["logger_backends"] = tuple(training_raw["logger_backends"])
    config = RLArmConfig(
        run=_build_dataclass(RLRunConfig, run_raw),
        dataset=_build_dataclass(
            DatasetConfig, cast(dict[str, Any], raw["dataset"])
        ),
        data=_build_dataclass(RLDataConfig, cast(dict[str, Any], raw["data"])),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        model=_build_dataclass(ModelConfig, cast(dict[str, Any], raw["model"])),
        reward=_build_dataclass(
            RLRewardConfig, cast(dict[str, Any], raw["reward"])
        ),
        training=_build_dataclass(VerlTrainingConfig, training_raw),
    )
    _validate_rl_arm_config(config)
    return config


def _validate_rl_arm_config(config: RLArmConfig) -> None:
    if config.run.phase != "rl_arm":
        raise ValueError("run.phase must be rl_arm")
    if not config.run.visible_gpu_indices:
        raise ValueError("run.visible_gpu_indices cannot be empty")
    if config.run.result_file is not None:
        result_file = Path(config.run.result_file)
        if result_file.name != config.run.result_file or not result_file.suffix:
            raise ValueError("run.result_file must be a filename with an extension")
    if len(set(config.run.visible_gpu_indices)) != len(
        config.run.visible_gpu_indices
    ):
        raise ValueError("run.visible_gpu_indices must be unique")
    if any(index < 0 for index in config.run.visible_gpu_indices):
        raise ValueError("run.visible_gpu_indices cannot contain negative values")
    if len(config.affordance.low_scores) != 3:
        raise ValueError("affordance.low_scores must contain three scores")
    if len(set(config.affordance.low_scores)) != 3:
        raise ValueError("affordance.low_scores must be unique")
    if config.reward.normalization_score != config.affordance.high_score:
        raise ValueError("reward.normalization_score must equal affordance.high_score")
    if config.reward.lambda_cot < 0.0:
        raise ValueError("reward.lambda_cot cannot be negative")
    if not 0.0 <= config.reward.affordance_removed_fraction <= 1.0:
        raise ValueError("reward.affordance_removed_fraction must be in [0, 1]")
    data = config.data
    if data.train_sample_count <= 0 or data.validation_sample_count <= 0:
        raise ValueError("RL data sample counts must be positive")
    if data.train_start_index < 0 or data.validation_start_index < 0:
        raise ValueError("RL data start indices cannot be negative")
    train_end = data.train_start_index + data.train_sample_count
    validation_end = data.validation_start_index + data.validation_sample_count
    if max(data.train_start_index, data.validation_start_index) < min(
        train_end, validation_end
    ):
        raise ValueError("RL train and validation source-index ranges must be disjoint")
    for count in (data.train_sample_count, data.validation_sample_count):
        regularizer_count = count * config.reward.affordance_removed_fraction
        if not regularizer_count.is_integer():
            raise ValueError("The configured regularizer fraction must yield exact counts")
    training = config.training
    if training.advantage_estimator != "grpo":
        raise ValueError("The v1 RL arm must use GRPO")
    positive_fields = {
        "total_training_steps": training.total_training_steps,
        "total_epochs": training.total_epochs,
        "train_batch_size": training.train_batch_size,
        "max_prompt_length": training.max_prompt_length,
        "max_response_length": training.max_response_length,
        "ppo_mini_batch_size": training.ppo_mini_batch_size,
        "ppo_micro_batch_size_per_gpu": training.ppo_micro_batch_size_per_gpu,
        "ppo_epochs": training.ppo_epochs,
        "rollout_n": training.rollout_n,
        "rollout_tensor_parallel_size": training.rollout_tensor_parallel_size,
        "rollout_max_num_batched_tokens": training.rollout_max_num_batched_tokens,
        "n_gpus_per_node": training.n_gpus_per_node,
        "nnodes": training.nnodes,
        "ray_num_cpus": training.ray_num_cpus,
        "max_actor_checkpoints": training.max_actor_checkpoints,
    }
    for name, value in positive_fields.items():
        if value <= 0:
            raise ValueError(f"training.{name} must be positive")
    if training.rollout_n < 2:
        raise ValueError("GRPO requires at least two rollouts per prompt")
    if training.n_gpus_per_node != len(config.run.visible_gpu_indices):
        raise ValueError("n_gpus_per_node must match visible_gpu_indices")
    if training.rollout_tensor_parallel_size > training.n_gpus_per_node:
        raise ValueError("rollout tensor parallelism exceeds available GPUs")
    if training.ppo_mini_batch_size > training.train_batch_size:
        raise ValueError("PPO mini-batch cannot exceed the train batch size")
    if training.train_batch_size * training.rollout_n % training.ppo_mini_batch_size:
        raise ValueError("Repeated rollout batch must divide into PPO mini-batches")
    micro_global = (
        training.ppo_micro_batch_size_per_gpu * training.n_gpus_per_node
    )
    if training.ppo_mini_batch_size % micro_global:
        raise ValueError("PPO mini-batch must divide into per-GPU micro-batches")
    if not 0.0 <= training.rollout_gpu_memory_utilization <= 1.0:
        raise ValueError("rollout_gpu_memory_utilization must be in [0, 1]")
    if not 0.0 <= training.rollout_top_p <= 1.0:
        raise ValueError("rollout_top_p must be in [0, 1]")
    if training.learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    required_checkpoint_contents = {"model", "optimizer", "extra"}
    if not required_checkpoint_contents.issubset(training.checkpoint_contents):
        raise ValueError("checkpoint_contents must include model, optimizer, and extra")
    if training.resume_mode not in {"disable", "auto"}:
        raise ValueError("resume_mode must be disable or auto")
    if config.run.arm_id == "A0" and config.reward.lambda_cot != 0.0:
        raise ValueError("A0 must have reward.lambda_cot = 0")
