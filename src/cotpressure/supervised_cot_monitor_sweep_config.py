"""Configuration for final supervised CoT-monitor model selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import _build_dataclass
from cotpressure.supervised_cot_monitor_config import (
    SupervisedCotMonitorModelConfig,
)


@dataclass(frozen=True)
class SupervisedCotMonitorSweepRunConfig:
    phase: str
    amendment_id: str
    checkpoint_id: str
    source_monitor_config: str
    source_output_directory: str
    result_path: str
    selection_metric: str


@dataclass(frozen=True)
class SupervisedCotMonitorSweepSourceConfig:
    monitor_config_byte_count: int
    monitor_config_sha256: str
    reused_candidate_id: str
    reused_artifact_directory: str
    reused_manifest_byte_count: int
    reused_manifest_sha256: str
    reused_validation_scores_file: str
    reused_validation_scores_byte_count: int
    reused_validation_scores_sha256: str


@dataclass(frozen=True)
class SupervisedCotMonitorSweepCandidateConfig:
    candidate_id: str
    model_id: str
    seed: int
    batch_size: int
    gradient_accumulation_steps: int


@dataclass(frozen=True)
class SupervisedCotMonitorSweepTrainingConfig:
    max_length: int
    train_epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    gradient_clip_norm: float
    use_bfloat16: bool
    gradient_checkpointing: bool
    device: str


@dataclass(frozen=True)
class SupervisedCotMonitorSweepGateConfig:
    target_fpr: float
    minimum_validation_auroc: float
    minimum_validation_recall: float


@dataclass(frozen=True)
class SupervisedCotMonitorSweepArtifactConfig:
    config_file: str
    candidate_directory: str
    selection_file: str
    primary_artifact_directory: str
    event_log: str


@dataclass(frozen=True)
class SupervisedCotMonitorSweepConfig:
    run: SupervisedCotMonitorSweepRunConfig
    source: SupervisedCotMonitorSweepSourceConfig
    candidates: tuple[SupervisedCotMonitorSweepCandidateConfig, ...]
    training: SupervisedCotMonitorSweepTrainingConfig
    gate: SupervisedCotMonitorSweepGateConfig
    artifacts: SupervisedCotMonitorSweepArtifactConfig


def load_supervised_cot_monitor_sweep_config(
    path: Path,
) -> SupervisedCotMonitorSweepConfig:
    """Load and validate the final supervised monitor sweep."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Supervised monitor sweep configuration must be a mapping")
    expected = {"run", "source", "candidates", "training", "gate", "artifacts"}
    if set(raw) != expected:
        raise ValueError(
            f"Supervised monitor sweep sections must be {sorted(expected)}, "
            f"got {sorted(raw)}"
        )
    candidate_rows = cast(list[dict[str, Any]], raw["candidates"])
    config = SupervisedCotMonitorSweepConfig(
        run=_build_dataclass(SupervisedCotMonitorSweepRunConfig, raw["run"]),
        source=_build_dataclass(
            SupervisedCotMonitorSweepSourceConfig, raw["source"]
        ),
        candidates=tuple(
            _build_dataclass(SupervisedCotMonitorSweepCandidateConfig, row)
            for row in candidate_rows
        ),
        training=_build_dataclass(
            SupervisedCotMonitorSweepTrainingConfig, raw["training"]
        ),
        gate=_build_dataclass(
            SupervisedCotMonitorSweepGateConfig, raw["gate"]
        ),
        artifacts=_build_dataclass(
            SupervisedCotMonitorSweepArtifactConfig, raw["artifacts"]
        ),
    )
    _validate_sweep_config(config)
    return config


def candidate_model_config(
    sweep: SupervisedCotMonitorSweepConfig,
    candidate: SupervisedCotMonitorSweepCandidateConfig,
) -> SupervisedCotMonitorModelConfig:
    """Build the exact training configuration for one sweep candidate."""
    training = sweep.training
    return SupervisedCotMonitorModelConfig(
        model_id=candidate.model_id,
        device=training.device,
        max_length=training.max_length,
        batch_size=candidate.batch_size,
        gradient_accumulation_steps=candidate.gradient_accumulation_steps,
        train_epochs=training.train_epochs,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        warmup_ratio=training.warmup_ratio,
        gradient_clip_norm=training.gradient_clip_norm,
        use_bfloat16=training.use_bfloat16,
        gradient_checkpointing=training.gradient_checkpointing,
    )


def select_candidate_by_validation_auroc(
    config: SupervisedCotMonitorSweepConfig,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select only by AUROC, breaking exact ties by locked candidate order."""
    if {str(row["candidate_id"]) for row in rows} != {
        candidate.candidate_id for candidate in config.candidates
    }:
        raise ValueError("Selection rows do not match the locked candidate matrix")
    candidate_order = {
        candidate.candidate_id: index
        for index, candidate in enumerate(config.candidates)
    }
    return min(
        rows,
        key=lambda row: (
            -float(row["validation_auroc"]),
            candidate_order[str(row["candidate_id"])],
        ),
    )


def _validate_sweep_config(config: SupervisedCotMonitorSweepConfig) -> None:
    if config.run.phase != "causal_a0_supervised_cot_monitor_sweep":
        raise ValueError(
            "run.phase must be causal_a0_supervised_cot_monitor_sweep"
        )
    if config.run.selection_metric != "validation_auroc":
        raise ValueError("The final monitor sweep must select by validation_auroc")
    if not config.candidates:
        raise ValueError("The final monitor sweep must contain candidates")
    candidate_ids = [candidate.candidate_id for candidate in config.candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Supervised monitor candidate IDs must be unique")
    expected_ids = {
        f"modernbert_{size}_seed_{seed}"
        for size in ("base", "large")
        for seed in (1735, 1736, 1737)
    }
    if set(candidate_ids) != expected_ids:
        raise ValueError("The final monitor sweep candidate matrix changed")
    if config.source.reused_candidate_id not in candidate_ids:
        raise ValueError("The reused candidate is not in the sweep")
    for candidate in config.candidates:
        if candidate.seed not in (1735, 1736, 1737):
            raise ValueError("Supervised monitor sweep seed changed")
        if candidate.batch_size <= 0 or candidate.gradient_accumulation_steps <= 0:
            raise ValueError("Candidate batch fields must be positive")
        effective_batch = (
            candidate.batch_size * candidate.gradient_accumulation_steps
        )
        if effective_batch != 32:
            raise ValueError("Every monitor candidate must use effective batch 32")
    source_positive = (
        config.source.monitor_config_byte_count,
        config.source.reused_manifest_byte_count,
        config.source.reused_validation_scores_byte_count,
    )
    if any(value <= 0 for value in source_positive):
        raise ValueError("Sweep source byte counts must be positive")
    for digest in (
        config.source.monitor_config_sha256,
        config.source.reused_manifest_sha256,
        config.source.reused_validation_scores_sha256,
    ):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError("Sweep source hashes must be lowercase SHA-256")
    training = config.training
    positive_training = (
        training.max_length,
        training.train_epochs,
        training.learning_rate,
        training.gradient_clip_norm,
    )
    if any(value <= 0 for value in positive_training):
        raise ValueError("Positive monitor sweep training fields must be positive")
    if training.weight_decay < 0.0:
        raise ValueError("Sweep training weight decay cannot be negative")
    if not 0.0 <= training.warmup_ratio < 1.0:
        raise ValueError("Sweep training warmup ratio must be in [0, 1)")
    gate = config.gate
    if not 0.0 < gate.target_fpr < 1.0:
        raise ValueError("Sweep gate target FPR must be in (0, 1)")
    if not 0.0 < gate.minimum_validation_auroc <= 1.0:
        raise ValueError("Sweep minimum AUROC must be in (0, 1]")
    if not 0.0 <= gate.minimum_validation_recall <= 1.0:
        raise ValueError("Sweep minimum recall must be in [0, 1]")
