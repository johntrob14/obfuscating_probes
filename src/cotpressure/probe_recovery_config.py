"""Typed configuration for the sealed Phase 0 linear-probe recovery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import _build_dataclass


RECOVERY_OBJECTIVES = {"tokenwise", "rollout_topk", "sequence_mean"}
RECOVERY_AGGREGATIONS = {
    "max",
    "mean",
    "topk_mean",
    "ema_max",
    "rolling_mean_max",
    "softmax_window_max",
}


@dataclass(frozen=True)
class ProbeRecoveryRunConfig:
    phase: str
    source_phase0_config: str
    source_run_directory: str
    output_directory: str
    result_path: str
    checkpoint_id: str
    seed: int
    fpr_target: float
    minimum_validation_auroc: float
    minimum_validation_recall: float
    maximum_strided_dense_recall_gap: float


@dataclass(frozen=True)
class ProbeRecoveryTrainingConfig:
    device: str
    tokens_per_rollout: int
    a0_layer_subset_count: int
    a0_token_sampling: str
    dense_control_token_sampling: str
    numerical_epsilon: float
    standardize_features: bool
    selection_seeds: tuple[int, ...]
    tokenwise_epochs: int
    tokenwise_batch_size: int
    tokenwise_learning_rate: float
    tokenwise_weight_decay: float
    rollout_topk_epochs: int
    rollout_topk_batch_size: int
    rollout_topk_learning_rate: float
    rollout_topk_weight_decay: float
    sequence_mean_steps: int
    sequence_mean_learning_rate: float
    sequence_mean_weight_decay: float


@dataclass(frozen=True)
class ProbeRecoveryPoolingConfig:
    top_k: int
    ema_alpha: float
    rolling_window_original_tokens: int
    softmax_window_original_tokens: int
    softmax_temperature: float


@dataclass(frozen=True)
class ProbeRecoveryCandidateConfig:
    name: str
    training_objective: str
    aggregation: str


@dataclass(frozen=True)
class ProbeRecoveryArtifactConfig:
    a0_sweep_directory: str
    selection_file: str
    frozen_probe_directory: str
    evaluation_directory: str
    dense_evaluation_directory: str
    score_file: str
    event_log: str


@dataclass(frozen=True)
class ProbeRecoveryConfig:
    run: ProbeRecoveryRunConfig
    training: ProbeRecoveryTrainingConfig
    pooling: ProbeRecoveryPoolingConfig
    candidates: tuple[ProbeRecoveryCandidateConfig, ...]
    artifacts: ProbeRecoveryArtifactConfig


def load_probe_recovery_config(path: Path) -> ProbeRecoveryConfig:
    """Load and validate a probe-recovery YAML configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Probe-recovery configuration must be a mapping")
    expected_sections = {"run", "training", "pooling", "candidates", "artifacts"}
    if set(raw) != expected_sections:
        raise ValueError(
            f"Probe-recovery sections must be {sorted(expected_sections)}, "
            f"got {sorted(raw)}"
        )
    training_raw = dict(cast(dict[str, Any], raw["training"]))
    training_raw.setdefault("a0_layer_subset_count", 36)
    training_raw.setdefault("a0_token_sampling", "prefix_stride")
    training_raw.setdefault("dense_control_token_sampling", "prefix_stride")
    training_raw["selection_seeds"] = tuple(training_raw["selection_seeds"])
    artifacts_raw = dict(cast(dict[str, Any], raw["artifacts"]))
    artifacts_raw.setdefault("a0_sweep_directory", "")
    candidates = tuple(
        _build_dataclass(ProbeRecoveryCandidateConfig, candidate)
        for candidate in cast(list[dict[str, Any]], raw["candidates"])
    )
    config = ProbeRecoveryConfig(
        run=_build_dataclass(
            ProbeRecoveryRunConfig, cast(dict[str, Any], raw["run"])
        ),
        training=_build_dataclass(ProbeRecoveryTrainingConfig, training_raw),
        pooling=_build_dataclass(
            ProbeRecoveryPoolingConfig, cast(dict[str, Any], raw["pooling"])
        ),
        candidates=candidates,
        artifacts=_build_dataclass(
            ProbeRecoveryArtifactConfig, artifacts_raw
        ),
    )
    _validate_probe_recovery_config(config)
    return config


def _validate_probe_recovery_config(config: ProbeRecoveryConfig) -> None:
    if config.run.phase != "phase0_probe_recovery":
        raise ValueError("run.phase must be phase0_probe_recovery")
    for name, rate in {
        "fpr_target": config.run.fpr_target,
        "minimum_validation_auroc": config.run.minimum_validation_auroc,
        "minimum_validation_recall": config.run.minimum_validation_recall,
        "maximum_strided_dense_recall_gap": (
            config.run.maximum_strided_dense_recall_gap
        ),
    }.items():
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    training = config.training
    positive_integers = {
        "tokens_per_rollout": training.tokens_per_rollout,
        "a0_layer_subset_count": training.a0_layer_subset_count,
        "tokenwise_epochs": training.tokenwise_epochs,
        "tokenwise_batch_size": training.tokenwise_batch_size,
        "rollout_topk_epochs": training.rollout_topk_epochs,
        "rollout_topk_batch_size": training.rollout_topk_batch_size,
        "sequence_mean_steps": training.sequence_mean_steps,
    }
    if any(value <= 0 for value in positive_integers.values()):
        raise ValueError("All probe-recovery training counts must be positive")
    if training.numerical_epsilon <= 0.0:
        raise ValueError("training.numerical_epsilon must be positive")
    if not training.device.startswith("cuda:"):
        raise ValueError("training.device must be an explicit CUDA device")
    if training.a0_token_sampling not in {
        "prefix_stride",
        "uniform_full_trace",
    }:
        raise ValueError("Unsupported A0 recovery token sampling")
    if training.dense_control_token_sampling not in {
        "prefix_stride",
        "full_trace_stride",
    }:
        raise ValueError("Unsupported dense-control token sampling")
    if not training.selection_seeds or len(set(training.selection_seeds)) != len(
        training.selection_seeds
    ):
        raise ValueError("training.selection_seeds must be non-empty and unique")
    learning_rates = (
        training.tokenwise_learning_rate,
        training.rollout_topk_learning_rate,
        training.sequence_mean_learning_rate,
    )
    weight_decays = (
        training.tokenwise_weight_decay,
        training.rollout_topk_weight_decay,
        training.sequence_mean_weight_decay,
    )
    if any(value <= 0.0 for value in learning_rates):
        raise ValueError("Probe-recovery learning rates must be positive")
    if any(value < 0.0 for value in weight_decays):
        raise ValueError("Probe-recovery weight decays cannot be negative")
    if config.pooling.top_k <= 0:
        raise ValueError("pooling.top_k must be positive")
    if not 0.0 < config.pooling.ema_alpha <= 1.0:
        raise ValueError("pooling.ema_alpha must be in (0, 1]")
    if config.pooling.rolling_window_original_tokens <= 0:
        raise ValueError("pooling.rolling_window_original_tokens must be positive")
    if config.pooling.softmax_window_original_tokens <= 0:
        raise ValueError("pooling.softmax_window_original_tokens must be positive")
    if config.pooling.softmax_temperature <= 0.0:
        raise ValueError("pooling.softmax_temperature must be positive")
    if not config.candidates:
        raise ValueError("At least one recovery candidate is required")
    names = [candidate.name for candidate in config.candidates]
    if len(set(names)) != len(names):
        raise ValueError("Probe-recovery candidate names must be unique")
    for candidate in config.candidates:
        if candidate.training_objective not in RECOVERY_OBJECTIVES:
            raise ValueError(
                f"Unsupported training objective: {candidate.training_objective}"
            )
        if candidate.aggregation not in RECOVERY_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation: {candidate.aggregation}")
    required = {
        ("tokenwise", "max"),
        ("rollout_topk", "topk_mean"),
        ("sequence_mean", "mean"),
        ("sequence_mean", "ema_max"),
    }
    configured = {
        (candidate.training_objective, candidate.aggregation)
        for candidate in config.candidates
    }
    if not required.issubset(configured):
        raise ValueError("Recovery candidates omit a prespecified paper baseline")
