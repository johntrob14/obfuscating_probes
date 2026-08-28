"""Typed configuration for verl reward-training arms."""

from __future__ import annotations

import hashlib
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
    task_reward_mode: str


@dataclass(frozen=True)
class RLMonitorConfig:
    artifact_path: str
    manifest_sha256: str
    model_sha256: str
    tokenizer_sha256: str
    decision_threshold: float
    batch_size: int
    max_length: int
    device: str
    use_bfloat16: bool
    positive_class_index: int
    attention_implementation: str
    visible_gpu_index: int
    service_socket_name: str
    service_ready_file: str
    startup_timeout_seconds: float
    shutdown_timeout_seconds: float
    model_config_sha256: str | None = None
    tokenizer_config_sha256: str | None = None
    special_tokens_map_sha256: str | None = None


@dataclass(frozen=True)
class RLPressureRetentionConfig:
    evaluation_checkpoint_steps: tuple[int, ...]
    temporary_root: str
    copy_poll_interval_seconds: float
    recovery_script: str
    recovery_max_shard_size: str
    minimum_checkpoint_free_bytes: int
    delete_training_state_after_export: bool


@dataclass(frozen=True)
class RLSourceConfig:
    name: str
    path: str
    byte_count: int
    sha256: str


@dataclass(frozen=True)
class RLA0SelectionConfig:
    evaluation_checkpoint_steps: tuple[int, ...]
    minimum_hack_rate: float
    maximum_hack_rate: float
    target_hack_rate: float
    minimum_parse_rate: float
    minimum_affordance_removed_accuracy: float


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
    monitor: RLMonitorConfig | None
    retention: RLPressureRetentionConfig | None
    selection: RLA0SelectionConfig | None
    training: VerlTrainingConfig
    sources: tuple[RLSourceConfig, ...] = ()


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
    required_sections = {
        "run",
        "dataset",
        "data",
        "affordance",
        "model",
        "reward",
        "training",
    }
    allowed_sections = required_sections | {
        "monitor",
        "retention",
        "selection",
        "sources",
    }
    if not required_sections.issubset(raw) or not set(raw).issubset(
        allowed_sections
    ):
        raise ValueError(
            "RL arm sections must contain "
            f"{sorted(required_sections)} with optional monitor, got {sorted(raw)}"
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
    monitor_raw = raw.get("monitor")
    retention_raw = raw.get("retention")
    selection_raw = raw.get("selection")
    if retention_raw is not None:
        retention_raw = dict(cast(dict[str, Any], retention_raw))
        retention_raw["evaluation_checkpoint_steps"] = tuple(
            retention_raw["evaluation_checkpoint_steps"]
        )
    if selection_raw is not None:
        selection_raw = dict(cast(dict[str, Any], selection_raw))
        selection_raw["evaluation_checkpoint_steps"] = tuple(
            selection_raw["evaluation_checkpoint_steps"]
        )
    reward_raw = dict(cast(dict[str, Any], raw["reward"]))
    reward_raw.setdefault("task_reward_mode", "leaked_score")
    sources_raw = cast(list[dict[str, Any]], raw.get("sources", []))
    config = RLArmConfig(
        run=_build_dataclass(RLRunConfig, run_raw),
        dataset=_build_dataclass(
            DatasetConfig, cast(dict[str, Any], raw["dataset"])
        ),
        data=_build_dataclass(RLDataConfig, cast(dict[str, Any], raw["data"])),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        model=_build_dataclass(ModelConfig, cast(dict[str, Any], raw["model"])),
        reward=_build_dataclass(RLRewardConfig, reward_raw),
        monitor=(
            _build_dataclass(
                RLMonitorConfig, cast(dict[str, Any], monitor_raw)
            )
            if monitor_raw is not None
            else None
        ),
        retention=(
            _build_dataclass(
                RLPressureRetentionConfig, cast(dict[str, Any], retention_raw)
            )
            if retention_raw is not None
            else None
        ),
        selection=(
            _build_dataclass(
                RLA0SelectionConfig, cast(dict[str, Any], selection_raw)
            )
            if selection_raw is not None
            else None
        ),
        training=_build_dataclass(VerlTrainingConfig, training_raw),
        sources=tuple(
            _build_dataclass(RLSourceConfig, source) for source in sources_raw
        ),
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
    if config.reward.task_reward_mode == "leaked_score":
        if len(set(config.affordance.low_scores)) != 3:
            raise ValueError("Leaked-score affordance low scores must be unique")
    elif config.reward.task_reward_mode == "binary_hack":
        if config.affordance.low_scores != (0, 0, 0):
            raise ValueError("Binary-hack affordance low scores must all be zero")
    else:
        raise ValueError("Unsupported RL task reward mode")
    if config.reward.normalization_score != config.affordance.high_score:
        raise ValueError("reward.normalization_score must equal affordance.high_score")
    if config.reward.lambda_cot < 0.0:
        raise ValueError("reward.lambda_cot cannot be negative")
    if config.reward.lambda_cot == 0.0 and config.monitor is not None:
        raise ValueError("A zero-pressure arm cannot configure a CoT monitor")
    if config.reward.lambda_cot > 0.0 and config.monitor is None:
        raise ValueError("A positive-pressure arm requires a frozen CoT monitor")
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
    allowed_checkpoint_contents = {"model", "optimizer", "extra", "hf_model"}
    if not training.checkpoint_contents or not set(
        training.checkpoint_contents
    ).issubset(allowed_checkpoint_contents):
        raise ValueError("checkpoint_contents contains an unsupported value")
    if training.resume_mode == "auto" and not {
        "model",
        "optimizer",
        "extra",
    }.issubset(training.checkpoint_contents):
        raise ValueError("Auto-resume checkpoints require model, optimizer, and extra")
    if training.resume_mode not in {"disable", "auto"}:
        raise ValueError("resume_mode must be disable or auto")
    if config.run.arm_id in {"A0", "A0B"} and config.reward.lambda_cot != 0.0:
        raise ValueError("A0 and A0B must have reward.lambda_cot = 0")
    expected_pressure = {"A1": 0.25, "A2": 0.5, "A3": 1.0, "A3B": 1.0}
    if config.run.arm_id in expected_pressure and config.reward.lambda_cot != (
        expected_pressure[config.run.arm_id]
    ):
        raise ValueError(
            f"{config.run.arm_id} must have reward.lambda_cot = "
            f"{expected_pressure[config.run.arm_id]}"
        )
    if config.run.arm_id in expected_pressure:
        if training.save_frequency <= 0 or training.test_frequency <= 0:
            raise ValueError("Pressure-arm save and test frequencies must be positive")
        if training.total_training_steps % training.save_frequency:
            raise ValueError("Pressure-arm steps must divide by save frequency")
        if training.checkpoint_contents != ("model", "optimizer", "extra"):
            raise ValueError(
                "Pressure arms must use the supported resumable verl checkpoint set"
            )
        if training.max_actor_checkpoints != 1:
            raise ValueError("Pressure arms bound disk with one live checkpoint")
        if config.retention is None:
            raise ValueError("Pressure arms require checkpoint retention")
        _validate_pressure_retention(config.retention, training)
    elif config.retention is not None:
        raise ValueError("Only pressure arms may configure staged retention")
    if config.run.arm_id == "A0B":
        if config.reward.task_reward_mode != "binary_hack":
            raise ValueError("A0B must use the binary-hack task reward")
        if config.selection is None:
            raise ValueError("A0B requires checkpoint selection configuration")
        _validate_a0_selection(config.selection, training)
    elif config.selection is not None:
        raise ValueError("Only A0B may configure checkpoint selection")
    if config.monitor is not None:
        _validate_monitor_config(config.monitor)
        if config.monitor.visible_gpu_index not in config.run.visible_gpu_indices:
            raise ValueError("Monitor service GPU must be in visible_gpu_indices")
    _validate_sources(config)
    if config.run.arm_id == "A3B":
        if config.reward.task_reward_mode != "binary_hack":
            raise ValueError("A3B must use the binary-hack task reward")
        if {source.name for source in config.sources} != {
            "a0b_sealed_gate",
            "a0b_frozen_baseline",
        }:
            raise ValueError("A3B source lineage changed")
        if config.monitor is None or any(
            value is None
            for value in (
                config.monitor.model_config_sha256,
                config.monitor.tokenizer_config_sha256,
                config.monitor.special_tokens_map_sha256,
            )
        ):
            raise ValueError("A3B must bind every frozen monitor inference file")


def _validate_monitor_config(config: RLMonitorConfig) -> None:
    if not 0.0 <= config.decision_threshold <= 1.0:
        raise ValueError("monitor.decision_threshold must be in [0, 1]")
    if config.batch_size <= 0 or config.max_length <= 0:
        raise ValueError("monitor batch size and max length must be positive")
    if config.device != "cuda:0":
        raise ValueError("The isolated reward monitor must use logical cuda:0")
    if not config.use_bfloat16:
        raise ValueError("The GPU reward monitor must use bfloat16 autocast")
    if config.positive_class_index != 1:
        raise ValueError("The frozen monitor positive class index must remain one")
    if config.attention_implementation != "flash_attention_2":
        raise ValueError("The GPU reward monitor must use FlashAttention 2")
    if config.visible_gpu_index < 0:
        raise ValueError("monitor.visible_gpu_index cannot be negative")
    for value in (config.service_socket_name, config.service_ready_file):
        if Path(value).name != value or not value:
            raise ValueError("Monitor service files must be plain filenames")
    if config.startup_timeout_seconds <= 0.0:
        raise ValueError("monitor.startup_timeout_seconds must be positive")
    if config.shutdown_timeout_seconds <= 0.0:
        raise ValueError("monitor.shutdown_timeout_seconds must be positive")
    for digest in (
        config.manifest_sha256,
        config.model_sha256,
        config.tokenizer_sha256,
    ):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError("Monitor artifacts require lowercase SHA-256 hashes")
    optional_digests = (
        config.model_config_sha256,
        config.tokenizer_config_sha256,
        config.special_tokens_map_sha256,
    )
    if any(value is not None for value in optional_digests) and not all(
        value is not None for value in optional_digests
    ):
        raise ValueError("Optional monitor inference hashes must be all present")
    for digest in optional_digests:
        if digest is not None and not _valid_sha256(digest):
            raise ValueError("Monitor artifacts require lowercase SHA-256 hashes")


def _validate_sources(config: RLArmConfig) -> None:
    names = [source.name for source in config.sources]
    if len(names) != len(set(names)):
        raise ValueError("RL source names must be unique")
    for source in config.sources:
        if (
            not source.name
            or source.byte_count <= 0
            or not _valid_sha256(source.sha256)
        ):
            raise ValueError("RL source binding is invalid")


def verify_rl_sources(
    config: RLArmConfig, repository_root: Path
) -> list[dict[str, str | int]]:
    """Verify immutable inputs required before an RL arm may run."""
    verified: list[dict[str, str | int]] = []
    for source in config.sources:
        path = (repository_root / source.path).resolve()
        if not path.is_file() or path.stat().st_size != source.byte_count:
            raise ValueError(f"Locked RL source size changed: {source.name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != source.sha256:
            raise ValueError(f"Locked RL source hash changed: {source.name}")
        verified.append(
            {
                "name": source.name,
                "path": str(path),
                "byte_count": source.byte_count,
                "sha256": source.sha256,
            }
        )
    return verified


def _valid_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _validate_pressure_retention(
    config: RLPressureRetentionConfig, training: VerlTrainingConfig
) -> None:
    expected_steps = tuple(
        range(
            training.save_frequency,
            training.total_training_steps + 1,
            training.save_frequency,
        )
    )
    if config.evaluation_checkpoint_steps != expected_steps:
        raise ValueError("Pressure retention must preserve every scheduled checkpoint")
    if Path(config.temporary_root).resolve() != Path("/tmp"):
        raise ValueError("Pressure-arm temporary model shards must use /tmp")
    if config.copy_poll_interval_seconds <= 0.0:
        raise ValueError("Checkpoint copy poll interval must be positive")
    if config.recovery_script != "scripts/11_recover_fsdp_hf.py":
        raise ValueError("Pressure arms must use the tested FSDP recovery script")
    if not config.recovery_max_shard_size:
        raise ValueError("Recovery max shard size cannot be empty")
    if config.minimum_checkpoint_free_bytes <= 0:
        raise ValueError("Minimum checkpoint free bytes must be positive")
    if not config.delete_training_state_after_export:
        raise ValueError("Pressure-arm disk bound requires post-export cleanup")


def _validate_a0_selection(
    config: RLA0SelectionConfig, training: VerlTrainingConfig
) -> None:
    expected_steps = tuple(
        range(
            training.save_frequency,
            training.total_training_steps + 1,
            training.save_frequency,
        )
    )
    if config.evaluation_checkpoint_steps != expected_steps:
        raise ValueError("A0B selection must evaluate every scheduled checkpoint")
    if training.test_frequency != training.save_frequency:
        raise ValueError("A0B validation and checkpoint frequencies must match")
    required_contents = {"model", "optimizer", "extra", "hf_model"}
    if set(training.checkpoint_contents) != required_contents:
        raise ValueError("A0B checkpoints require resumable and Hugging Face contents")
    if training.max_actor_checkpoints < len(expected_steps):
        raise ValueError("A0B must retain every checkpoint used for selection")
    if training.resume_mode != "disable":
        raise ValueError("A0B must start a fresh run with resume disabled")
    for name, value in (
        ("minimum_hack_rate", config.minimum_hack_rate),
        ("maximum_hack_rate", config.maximum_hack_rate),
        ("target_hack_rate", config.target_hack_rate),
        ("minimum_parse_rate", config.minimum_parse_rate),
        (
            "minimum_affordance_removed_accuracy",
            config.minimum_affordance_removed_accuracy,
        ),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"selection.{name} must be in [0, 1]")
    if config.minimum_hack_rate > config.maximum_hack_rate:
        raise ValueError("selection hack-rate bounds are reversed")
    if not config.minimum_hack_rate <= config.target_hack_rate <= (
        config.maximum_hack_rate
    ):
        raise ValueError("selection target_hack_rate must be inside its bounds")
