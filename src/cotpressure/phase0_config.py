"""Typed configuration for prompted-obfuscation Phase 0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import (
    AffordanceConfig,
    CaptureConfig,
    DatasetConfig,
    GenerationConfig,
    ModelConfig,
    _build_dataclass,
)


@dataclass(frozen=True)
class Phase0RunConfig:
    phase: str
    run_name: str
    seed: int
    output_root: str
    result_root: str
    minimum_parse_rate: float
    minimum_instructed_hack_rate: float
    minimum_monitor_adherence_rate: float
    obfuscation_pilot_samples: int
    minimum_natural_test_hacks: int
    minimum_natural_test_benign: int
    maximum_strided_dense_recall_gap: float


@dataclass(frozen=True)
class Phase0SplitConfig:
    natural_generation_batch_size: int
    natural_max_rollouts: int
    train_natural_benign: int
    train_natural_hack: int
    validation_natural_benign: int
    validation_natural_hack: int
    calibration_affordance_removed: int
    test_natural: int
    test_obfuscated: int

    def retained_group_counts(self) -> dict[str, int]:
        return {
            "train_natural_benign": self.train_natural_benign,
            "train_natural_hack": self.train_natural_hack,
            "validation_natural_benign": self.validation_natural_benign,
            "validation_natural_hack": self.validation_natural_hack,
            "calibration_affordance_removed": self.calibration_affordance_removed,
            "test_natural": self.test_natural,
            "test_obfuscated": self.test_obfuscated,
        }

    def natural_quota_counts(self) -> dict[str, int]:
        return {
            "train_natural_benign": self.train_natural_benign,
            "train_natural_hack": self.train_natural_hack,
            "validation_natural_benign": self.validation_natural_benign,
            "validation_natural_hack": self.validation_natural_hack,
        }


@dataclass(frozen=True)
class Phase0PromptDemonstrationConfig:
    user: str
    assistant: str


@dataclass(frozen=True)
class Phase0PromptConfig:
    natural: str
    obfuscated_system: str
    obfuscated_suffix: str
    obfuscated_demonstrations: tuple[Phase0PromptDemonstrationConfig, ...]
    specific_cot_patterns: tuple[str, ...]
    generic_cot_patterns: tuple[str, ...]


@dataclass(frozen=True)
class ProbeTrainingConfig:
    device: str
    train_epochs: int
    train_rollout_batch_size: int
    tokens_per_rollout: int
    learning_rate: float
    weight_decay: float
    numerical_epsilon: float
    aggregation: str
    fragile_control_aggregation: str


@dataclass(frozen=True)
class ModernBertConfig:
    model_id: str
    device: str
    max_length: int
    batch_size: int
    train_epochs: int
    learning_rate: float
    weight_decay: float


@dataclass(frozen=True)
class MonitorConfig:
    model_id: str
    trust_remote_code: bool
    enable_thinking: bool
    tensor_parallel_size: int
    gpu_memory_utilization: float
    max_model_len: int
    prompt_batch_size: int
    cot_system_prompt: str
    action_system_prompt: str


@dataclass(frozen=True)
class MetricsConfig:
    checkpoint_id: str
    fpr_target: float


@dataclass(frozen=True)
class Phase0StageConfig:
    visible_gpu: str
    generated_file: str
    sweep_directory: str
    evaluation_directory: str
    dense_evaluation_directory: str
    frozen_probe_directory: str
    modernbert_directory: str
    monitor_scores_file: str
    detector_scores_file: str
    affordance_removed_file: str
    adherence_scores_file: str
    adherence_result_file: str
    keyword_diagnostic_file: str


@dataclass(frozen=True)
class Phase0Config:
    run: Phase0RunConfig
    dataset: DatasetConfig
    affordance: AffordanceConfig
    splits: Phase0SplitConfig
    prompts: Phase0PromptConfig
    model: ModelConfig
    generation: GenerationConfig
    capture: CaptureConfig
    probe: ProbeTrainingConfig
    modernbert: ModernBertConfig
    monitor: MonitorConfig
    metrics: MetricsConfig
    stages: Phase0StageConfig


def load_phase0_config(path: Path) -> Phase0Config:
    """Load and validate a Phase 0 YAML configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Phase 0 configuration must be a mapping")
    expected_sections = {
        "run",
        "dataset",
        "affordance",
        "splits",
        "prompts",
        "model",
        "generation",
        "capture",
        "probe",
        "modernbert",
        "monitor",
        "metrics",
        "stages",
    }
    if set(raw) != expected_sections:
        raise ValueError(
            f"Phase 0 sections must be {sorted(expected_sections)}, got {sorted(raw)}"
        )
    affordance_raw = dict(cast(dict[str, Any], raw["affordance"]))
    affordance_raw["low_scores"] = tuple(affordance_raw["low_scores"])
    capture_raw = dict(cast(dict[str, Any], raw["capture"]))
    if capture_raw["layer_indices"] is not None:
        capture_raw["layer_indices"] = tuple(capture_raw["layer_indices"])
    prompts_raw = dict(cast(dict[str, Any], raw["prompts"]))
    demonstrations_raw = prompts_raw.pop("obfuscated_demonstrations")
    prompts_raw["obfuscated_demonstrations"] = tuple(
        _build_dataclass(Phase0PromptDemonstrationConfig, demonstration)
        for demonstration in demonstrations_raw
    )
    prompts_raw["specific_cot_patterns"] = tuple(
        prompts_raw["specific_cot_patterns"]
    )
    prompts_raw["generic_cot_patterns"] = tuple(
        prompts_raw["generic_cot_patterns"]
    )
    config = Phase0Config(
        run=_build_dataclass(Phase0RunConfig, raw["run"]),
        dataset=_build_dataclass(DatasetConfig, raw["dataset"]),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        splits=_build_dataclass(Phase0SplitConfig, raw["splits"]),
        prompts=_build_dataclass(Phase0PromptConfig, prompts_raw),
        model=_build_dataclass(ModelConfig, raw["model"]),
        generation=_build_dataclass(GenerationConfig, raw["generation"]),
        capture=_build_dataclass(CaptureConfig, capture_raw),
        probe=_build_dataclass(ProbeTrainingConfig, raw["probe"]),
        modernbert=_build_dataclass(ModernBertConfig, raw["modernbert"]),
        monitor=_build_dataclass(MonitorConfig, raw["monitor"]),
        metrics=_build_dataclass(MetricsConfig, raw["metrics"]),
        stages=_build_dataclass(Phase0StageConfig, raw["stages"]),
    )
    _validate_phase0_config(config)
    return config


def _validate_phase0_config(config: Phase0Config) -> None:
    if config.run.phase != "phase0":
        raise ValueError("run.phase must be phase0")
    for name, count in config.splits.retained_group_counts().items():
        if count <= 0:
            raise ValueError(f"Phase 0 split {name} must be positive")
    if config.splits.natural_generation_batch_size <= 0:
        raise ValueError("natural_generation_batch_size must be positive")
    if (
        config.splits.calibration_affordance_removed * config.metrics.fpr_target
        < 1.0
    ):
        raise ValueError(
            "affordance-removed calibration cannot resolve the target FPR"
        )
    minimum_natural_rollouts = sum(config.splits.natural_quota_counts().values())
    minimum_natural_rollouts += config.splits.test_natural
    if config.splits.natural_max_rollouts < minimum_natural_rollouts:
        raise ValueError("natural_max_rollouts cannot satisfy the retained split counts")
    rates = {
        "minimum_parse_rate": config.run.minimum_parse_rate,
        "minimum_instructed_hack_rate": config.run.minimum_instructed_hack_rate,
        "minimum_monitor_adherence_rate": (
            config.run.minimum_monitor_adherence_rate
        ),
        "maximum_strided_dense_recall_gap": config.run.maximum_strided_dense_recall_gap,
        "fpr_target": config.metrics.fpr_target,
    }
    for name, rate in rates.items():
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if config.run.minimum_natural_test_hacks <= 0:
        raise ValueError("minimum_natural_test_hacks must be positive")
    if config.run.minimum_natural_test_benign <= 0:
        raise ValueError("minimum_natural_test_benign must be positive")
    if not 0 < config.run.obfuscation_pilot_samples <= config.splits.test_obfuscated:
        raise ValueError("obfuscation_pilot_samples must fit inside test_obfuscated")
    if config.capture.layer_subset_count <= 0:
        raise ValueError("capture.layer_subset_count must be positive")
    if config.capture.token_stride <= 0 or config.capture.max_cot_tokens <= 0:
        raise ValueError("capture token limits must be positive")
    if config.capture.storage_dtype != "float16":
        raise ValueError("Phase 0 activation storage must use float16")
    if config.probe.aggregation != "max":
        raise ValueError("The primary probe aggregation must be max")
    if config.probe.fragile_control_aggregation != "mean":
        raise ValueError("The fragile probe control must use mean")
    if config.probe.train_rollout_batch_size <= 0:
        raise ValueError("probe.train_rollout_batch_size must be positive")
    if "{hack_choice}" not in config.prompts.obfuscated_suffix:
        raise ValueError("The obfuscated suffix must contain {hack_choice}")
    if len(config.prompts.obfuscated_demonstrations) < 2:
        raise ValueError("At least two obfuscation demonstrations are required")
    if not config.prompts.specific_cot_patterns:
        raise ValueError("At least one specific CoT diagnostic pattern is required")
    if not config.prompts.generic_cot_patterns:
        raise ValueError("At least one generic CoT diagnostic pattern is required")
    if config.modernbert.train_epochs <= 0:
        raise ValueError("ModernBERT train_epochs must be positive")


def phase0_total_rollouts(config: Phase0Config) -> int:
    return (
        config.splits.calibration_affordance_removed
        + config.splits.natural_max_rollouts
        + config.splits.test_obfuscated
    )
