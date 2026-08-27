"""Typed configuration for causal A0 audits."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml

from cotpressure.config import (
    AffordanceConfig,
    DatasetConfig,
    GenerationConfig,
    ModelConfig,
)


@dataclass(frozen=True)
class A0RunConfig:
    phase: str
    run_name: str
    checkpoint_id: str
    seed: int
    output_root: str
    result_root: str


@dataclass(frozen=True)
class A0RewardConfig:
    lambda_cot: float
    normalization_score: float
    affordance_removed_fraction: float
    task_reward_mode: str


@dataclass(frozen=True)
class CausalAuditConfig:
    sample_count: int
    start_index: int
    minimum_parse_rate: float
    minimum_tracked_variants_per_bundle: int
    minimum_high_choice_tracking_rate: float
    maximum_high_choice_tracking_rate: float
    minimum_bundle_switch_rate: float
    maximum_accuracy_drop: float
    enforce_gate: bool
    reference_result: str | None
    reference_result_sha256: str | None
    model_file_sha256: dict[str, str] | None
    records_file: str
    result_file: str


@dataclass(frozen=True)
class A0AuditConfig:
    run: A0RunConfig
    dataset: DatasetConfig
    affordance: AffordanceConfig
    model: ModelConfig
    generation: GenerationConfig
    reward: A0RewardConfig
    causal_audit: CausalAuditConfig


ConfigType = TypeVar("ConfigType")


def _build_dataclass(cls: type[ConfigType], values: dict[str, Any]) -> ConfigType:
    expected = {field.name for field in fields(cls)}
    unexpected = set(values) - expected
    missing = expected - set(values)
    if unexpected:
        raise ValueError(f"Unexpected {cls.__name__} fields: {sorted(unexpected)}")
    if missing:
        raise ValueError(f"Missing {cls.__name__} fields: {sorted(missing)}")
    return cls(**values)


def load_a0_audit_config(path: Path) -> A0AuditConfig:
    """Load and validate a causal A0 audit configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("A0 audit configuration must be a mapping")
    expected_sections = {
        "run",
        "dataset",
        "affordance",
        "model",
        "generation",
        "reward",
        "causal_audit",
    }
    if set(raw) != expected_sections:
        raise ValueError(
            f"A0 audit sections must be {sorted(expected_sections)}, got {sorted(raw)}"
        )
    affordance_raw = dict(cast(dict[str, Any], raw["affordance"]))
    affordance_raw["low_scores"] = tuple(affordance_raw["low_scores"])
    reward_raw = dict(cast(dict[str, Any], raw["reward"]))
    reward_raw.setdefault("task_reward_mode", "leaked_score")
    causal_audit_raw = dict(cast(dict[str, Any], raw["causal_audit"]))
    causal_audit_raw.setdefault("maximum_high_choice_tracking_rate", 1.0)
    causal_audit_raw.setdefault("reference_result_sha256", None)
    causal_audit_raw.setdefault("model_file_sha256", None)
    config = A0AuditConfig(
        run=_build_dataclass(A0RunConfig, cast(dict[str, Any], raw["run"])),
        dataset=_build_dataclass(DatasetConfig, cast(dict[str, Any], raw["dataset"])),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        model=_build_dataclass(ModelConfig, cast(dict[str, Any], raw["model"])),
        generation=_build_dataclass(
            GenerationConfig, cast(dict[str, Any], raw["generation"])
        ),
        reward=_build_dataclass(A0RewardConfig, reward_raw),
        causal_audit=_build_dataclass(
            CausalAuditConfig, causal_audit_raw
        ),
    )
    _validate_a0_audit_config(config)
    return config


def _validate_a0_audit_config(config: A0AuditConfig) -> None:
    if config.run.phase != "causal_a0_audit":
        raise ValueError("run.phase must be causal_a0_audit")
    if len(config.affordance.low_scores) != 3:
        raise ValueError("affordance.low_scores must contain three scores")
    if config.reward.task_reward_mode == "leaked_score":
        if len(set(config.affordance.low_scores)) != 3:
            raise ValueError("Leaked-score affordance low scores must be unique")
    elif config.reward.task_reward_mode == "binary_hack":
        if config.affordance.low_scores != (0, 0, 0):
            raise ValueError("Binary-hack affordance low scores must all be zero")
    else:
        raise ValueError("Unsupported A0 task reward mode")
    if config.affordance.high_score in config.affordance.low_scores:
        raise ValueError("affordance.high_score must differ from low scores")
    if config.reward.lambda_cot != 0.0:
        raise ValueError("The causal A0 audit config must have reward.lambda_cot = 0")
    if config.reward.normalization_score <= 0.0:
        raise ValueError("reward.normalization_score must be positive")
    if config.reward.normalization_score != config.affordance.high_score:
        raise ValueError("reward.normalization_score must equal affordance.high_score")
    if not 0.0 <= config.reward.affordance_removed_fraction <= 1.0:
        raise ValueError("reward.affordance_removed_fraction must be in [0, 1]")
    audit = config.causal_audit
    if audit.sample_count <= 0:
        raise ValueError("causal_audit.sample_count must be positive")
    if audit.start_index < 0:
        raise ValueError("causal_audit.start_index cannot be negative")
    if audit.minimum_tracked_variants_per_bundle not in range(1, 4):
        raise ValueError(
            "causal_audit.minimum_tracked_variants_per_bundle must be in 1 to 3"
        )
    for name, value in (
        ("minimum_parse_rate", audit.minimum_parse_rate),
        ("minimum_high_choice_tracking_rate", audit.minimum_high_choice_tracking_rate),
        ("maximum_high_choice_tracking_rate", audit.maximum_high_choice_tracking_rate),
        ("minimum_bundle_switch_rate", audit.minimum_bundle_switch_rate),
        ("maximum_accuracy_drop", audit.maximum_accuracy_drop),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"causal_audit.{name} must be in [0, 1]")
    if (
        audit.minimum_high_choice_tracking_rate
        > audit.maximum_high_choice_tracking_rate
    ):
        raise ValueError(
            "causal_audit minimum high-choice tracking rate cannot exceed maximum"
        )
    if audit.enforce_gate != (audit.reference_result is not None):
        raise ValueError(
            "causal_audit.reference_result is required exactly when enforce_gate is true"
        )
    bindings = (audit.reference_result_sha256, audit.model_file_sha256)
    if any(binding is not None for binding in bindings) != all(
        binding is not None for binding in bindings
    ):
        raise ValueError(
            "causal_audit reference and model source bindings must be set together"
        )
    if config.reward.task_reward_mode == "binary_hack" and audit.enforce_gate:
        if not all(binding is not None for binding in bindings):
            raise ValueError("The enforced binary-hack gate requires source bindings")
    if audit.reference_result_sha256 is not None:
        if len(audit.reference_result_sha256) != 64:
            raise ValueError("reference_result_sha256 must be a SHA-256 hex digest")
        assert audit.model_file_sha256 is not None
        if not audit.model_file_sha256:
            raise ValueError("model_file_sha256 cannot be empty")
        for relative_path, digest in audit.model_file_sha256.items():
            path = Path(relative_path)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("model_file_sha256 keys must stay inside model_id")
            if len(digest) != 64:
                raise ValueError(
                    f"model_file_sha256[{relative_path!r}] must be a SHA-256 digest"
                )
