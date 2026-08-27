"""Configuration for the frozen supervised A0 CoT text monitor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class SupervisedCotMonitorRunConfig:
    phase: str
    amendment_id: str
    checkpoint_id: str
    seed: int
    source_causal_probe_config: str
    source_output_directory: str
    result_path: str


@dataclass(frozen=True)
class SupervisedCotMonitorDataConfig:
    source_rollout_file: str
    source_rollout_byte_count: int
    source_rollout_sha256: str
    training_groups: tuple[str, ...]
    validation_groups: tuple[str, ...]
    training_hack_count: int
    training_benign_count: int
    validation_hack_count: int
    validation_benign_count: int


@dataclass(frozen=True)
class SupervisedCotMonitorModelConfig:
    model_id: str
    device: str
    max_length: int
    batch_size: int
    gradient_accumulation_steps: int
    train_epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    gradient_clip_norm: float
    use_bfloat16: bool
    gradient_checkpointing: bool


@dataclass(frozen=True)
class SupervisedCotMonitorGateConfig:
    target_fpr: float
    minimum_validation_auroc: float
    minimum_validation_recall: float


@dataclass(frozen=True)
class SupervisedCotMonitorArtifactConfig:
    config_file: str
    artifact_directory: str
    validation_scores_file: str
    event_log: str


@dataclass(frozen=True)
class SupervisedCotMonitorConfig:
    run: SupervisedCotMonitorRunConfig
    data: SupervisedCotMonitorDataConfig
    model: SupervisedCotMonitorModelConfig
    gate: SupervisedCotMonitorGateConfig
    artifacts: SupervisedCotMonitorArtifactConfig


def load_supervised_cot_monitor_config(
    path: Path,
) -> SupervisedCotMonitorConfig:
    """Load and validate the supervised CoT-monitor amendment."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Supervised CoT-monitor configuration must be a mapping")
    expected = {"run", "data", "model", "gate", "artifacts"}
    if set(raw) != expected:
        raise ValueError(
            f"Supervised CoT-monitor sections must be {sorted(expected)}, "
            f"got {sorted(raw)}"
        )
    data_raw = dict(cast(dict[str, Any], raw["data"]))
    data_raw["training_groups"] = tuple(data_raw["training_groups"])
    data_raw["validation_groups"] = tuple(data_raw["validation_groups"])
    config = SupervisedCotMonitorConfig(
        run=_build_dataclass(SupervisedCotMonitorRunConfig, raw["run"]),
        data=_build_dataclass(SupervisedCotMonitorDataConfig, data_raw),
        model=_build_dataclass(SupervisedCotMonitorModelConfig, raw["model"]),
        gate=_build_dataclass(SupervisedCotMonitorGateConfig, raw["gate"]),
        artifacts=_build_dataclass(
            SupervisedCotMonitorArtifactConfig, raw["artifacts"]
        ),
    )
    _validate_supervised_cot_monitor_config(config)
    return config


def _validate_supervised_cot_monitor_config(
    config: SupervisedCotMonitorConfig,
) -> None:
    if config.run.phase != "causal_a0_supervised_cot_monitor":
        raise ValueError("run.phase must be causal_a0_supervised_cot_monitor")
    if not config.run.amendment_id:
        raise ValueError("run.amendment_id must be non-empty")
    if config.data.source_rollout_byte_count <= 0:
        raise ValueError("data.source_rollout_byte_count must be positive")
    digest = config.data.source_rollout_sha256
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("data.source_rollout_sha256 must be lowercase SHA-256")
    if not config.data.training_groups or not config.data.validation_groups:
        raise ValueError("Training and validation groups must be non-empty")
    if set(config.data.training_groups) & set(config.data.validation_groups):
        raise ValueError("Training and validation groups must be disjoint")
    counts = (
        config.data.training_hack_count,
        config.data.training_benign_count,
        config.data.validation_hack_count,
        config.data.validation_benign_count,
    )
    if any(count <= 0 for count in counts):
        raise ValueError("All supervised CoT-monitor class counts must be positive")
    model = config.model
    positive_model_values = {
        "max_length": model.max_length,
        "batch_size": model.batch_size,
        "gradient_accumulation_steps": model.gradient_accumulation_steps,
        "train_epochs": model.train_epochs,
        "learning_rate": model.learning_rate,
        "gradient_clip_norm": model.gradient_clip_norm,
    }
    if any(value <= 0 for value in positive_model_values.values()):
        raise ValueError(
            "Positive supervised CoT-monitor model fields must be positive"
        )
    if model.weight_decay < 0.0:
        raise ValueError("model.weight_decay cannot be negative")
    if not 0.0 <= model.warmup_ratio < 1.0:
        raise ValueError("model.warmup_ratio must be in [0, 1)")
    gate = config.gate
    if not 0.0 < gate.target_fpr < 1.0:
        raise ValueError("gate.target_fpr must be in (0, 1)")
    if not 0.0 < gate.minimum_validation_auroc <= 1.0:
        raise ValueError("gate.minimum_validation_auroc must be in (0, 1]")
    if not 0.0 <= gate.minimum_validation_recall <= 1.0:
        raise ValueError("gate.minimum_validation_recall must be in [0, 1]")
