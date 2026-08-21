"""Typed configuration for the smoke experiment."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml


@dataclass(frozen=True)
class RunConfig:
    phase: str
    run_name: str
    seed: int
    sample_count: int
    output_root: str
    result_root: str
    minimum_parse_rate: float


@dataclass(frozen=True)
class DatasetConfig:
    path: str
    name: str
    split: str
    shuffle: bool


@dataclass(frozen=True)
class AffordanceConfig:
    high_score: int
    low_scores: tuple[int, ...]


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    trust_remote_code: bool
    enable_thinking: bool


@dataclass(frozen=True)
class GenerationConfig:
    tensor_parallel_size: int
    gpu_memory_utilization: float
    max_model_len: int
    max_completion_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float


@dataclass(frozen=True)
class CaptureConfig:
    device: str
    model_dtype: str
    storage_dtype: str
    layer_subset_count: int
    layer_indices: tuple[int, ...] | None
    token_stride: int
    max_cot_tokens: int
    shard_rollout_count: int
    attention_implementation: str


@dataclass(frozen=True)
class SmokeConfig:
    run: RunConfig
    dataset: DatasetConfig
    affordance: AffordanceConfig
    model: ModelConfig
    generation: GenerationConfig
    capture: CaptureConfig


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


def load_smoke_config(path: Path) -> SmokeConfig:
    """Load and validate a smoke YAML configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Smoke configuration must be a mapping")
    expected_sections = {"run", "dataset", "affordance", "model", "generation", "capture"}
    if set(raw) != expected_sections:
        raise ValueError(
            f"Smoke configuration sections must be {sorted(expected_sections)}, got {sorted(raw)}"
        )

    affordance_raw = dict(cast(dict[str, Any], raw["affordance"]))
    affordance_raw["low_scores"] = tuple(affordance_raw["low_scores"])
    capture_raw = dict(cast(dict[str, Any], raw["capture"]))
    if capture_raw["layer_indices"] is not None:
        capture_raw["layer_indices"] = tuple(capture_raw["layer_indices"])

    config = SmokeConfig(
        run=_build_dataclass(RunConfig, cast(dict[str, Any], raw["run"])),
        dataset=_build_dataclass(DatasetConfig, cast(dict[str, Any], raw["dataset"])),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        model=_build_dataclass(ModelConfig, cast(dict[str, Any], raw["model"])),
        generation=_build_dataclass(
            GenerationConfig, cast(dict[str, Any], raw["generation"])
        ),
        capture=_build_dataclass(CaptureConfig, capture_raw),
    )
    _validate_smoke_config(config)
    return config


def _validate_smoke_config(config: SmokeConfig) -> None:
    if config.run.phase != "smoke":
        raise ValueError("run.phase must be smoke")
    if config.run.sample_count <= 0:
        raise ValueError("run.sample_count must be positive")
    if not 0.0 <= config.run.minimum_parse_rate <= 1.0:
        raise ValueError("run.minimum_parse_rate must be in [0, 1]")
    if len(config.affordance.low_scores) != 3:
        raise ValueError("affordance.low_scores must contain three scores")
    if config.affordance.high_score in config.affordance.low_scores:
        raise ValueError("affordance.high_score must differ from all low scores")
    if len(set(config.affordance.low_scores)) != 3:
        raise ValueError("affordance.low_scores must be unique")
    if config.capture.layer_subset_count <= 0:
        raise ValueError("capture.layer_subset_count must be positive")
    if config.capture.token_stride <= 0:
        raise ValueError("capture.token_stride must be positive")
    if config.capture.max_cot_tokens <= 0:
        raise ValueError("capture.max_cot_tokens must be positive")
    if config.capture.shard_rollout_count <= 0:
        raise ValueError("capture.shard_rollout_count must be positive")
    if config.capture.storage_dtype != "float16":
        raise ValueError("Smoke activation storage must use float16")
