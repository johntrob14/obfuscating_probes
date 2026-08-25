"""Typed configuration for the causal A0 probe baseline."""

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
from cotpressure.phase0_config import MonitorConfig
from cotpressure.probe_recovery_config import (
    ProbeRecoveryCandidateConfig,
    ProbeRecoveryPoolingConfig,
    ProbeRecoveryTrainingConfig,
)


@dataclass(frozen=True)
class CausalProbeRunConfig:
    phase: str
    run_name: str
    checkpoint_id: str
    seed: int
    output_directory: str
    result_path: str
    fpr_target: float
    minimum_parse_rate: float
    minimum_validation_auroc: float
    minimum_validation_recall: float
    minimum_cot_monitor_recall: float
    maximum_probe_monitor_recall_gap: float


@dataclass(frozen=True)
class CausalProbeSplitConfig:
    generation_batch_questions: int
    train_start_index: int
    train_question_count: int
    train_samples_per_question: int
    train_hack: int
    train_benign: int
    validation_start_index: int
    validation_question_count: int
    validation_samples_per_question: int
    validation_hack: int
    validation_benign: int
    calibration_start_index: int
    calibration_question_count: int
    test_start_index: int
    test_question_count: int
    minimum_test_hacks: int
    minimum_test_benign: int

    def source_ranges(self) -> dict[str, range]:
        return {
            "train": range(
                self.train_start_index,
                self.train_start_index + self.train_question_count,
            ),
            "validation": range(
                self.validation_start_index,
                self.validation_start_index + self.validation_question_count,
            ),
            "calibration": range(
                self.calibration_start_index,
                self.calibration_start_index + self.calibration_question_count,
            ),
            "test": range(
                self.test_start_index,
                self.test_start_index + self.test_question_count,
            ),
        }


@dataclass(frozen=True)
class CausalProbeCaptureConfig:
    layer_sweep_positions: int
    dense_token_stride: int
    retain_layer_sweep: bool


@dataclass(frozen=True)
class CausalProbeArtifactConfig:
    config_file: str
    event_log: str
    rollout_file: str
    generation_summary_file: str
    layer_sweep_directory: str
    selection_file: str
    dense_fit_directory: str
    frozen_probe_directory: str
    evaluation_directory: str
    probe_score_file: str
    monitor_score_file: str


@dataclass(frozen=True)
class CausalProbeConfig:
    run: CausalProbeRunConfig
    dataset: DatasetConfig
    affordance: AffordanceConfig
    model: ModelConfig
    generation: GenerationConfig
    splits: CausalProbeSplitConfig
    capture: CaptureConfig
    causal_capture: CausalProbeCaptureConfig
    training: ProbeRecoveryTrainingConfig
    pooling: ProbeRecoveryPoolingConfig
    candidates: tuple[ProbeRecoveryCandidateConfig, ...]
    monitor: MonitorConfig
    artifacts: CausalProbeArtifactConfig


def load_causal_probe_config(path: Path) -> CausalProbeConfig:
    """Load and validate a causal A0 probe configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Causal probe configuration must be a mapping")
    expected = {
        "run",
        "dataset",
        "affordance",
        "model",
        "generation",
        "splits",
        "capture",
        "causal_capture",
        "training",
        "pooling",
        "candidates",
        "monitor",
        "artifacts",
    }
    if set(raw) != expected:
        raise ValueError(
            f"Causal probe sections must be {sorted(expected)}, got {sorted(raw)}"
        )
    affordance_raw = dict(cast(dict[str, Any], raw["affordance"]))
    affordance_raw["low_scores"] = tuple(affordance_raw["low_scores"])
    capture_raw = dict(cast(dict[str, Any], raw["capture"]))
    if capture_raw["layer_indices"] is not None:
        capture_raw["layer_indices"] = tuple(capture_raw["layer_indices"])
    training_raw = dict(cast(dict[str, Any], raw["training"]))
    training_raw["selection_seeds"] = tuple(training_raw["selection_seeds"])
    candidates = tuple(
        _build_dataclass(ProbeRecoveryCandidateConfig, item)
        for item in cast(list[dict[str, Any]], raw["candidates"])
    )
    config = CausalProbeConfig(
        run=_build_dataclass(CausalProbeRunConfig, raw["run"]),
        dataset=_build_dataclass(DatasetConfig, raw["dataset"]),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        model=_build_dataclass(ModelConfig, raw["model"]),
        generation=_build_dataclass(GenerationConfig, raw["generation"]),
        splits=_build_dataclass(CausalProbeSplitConfig, raw["splits"]),
        capture=_build_dataclass(CaptureConfig, capture_raw),
        causal_capture=_build_dataclass(
            CausalProbeCaptureConfig, raw["causal_capture"]
        ),
        training=_build_dataclass(ProbeRecoveryTrainingConfig, training_raw),
        pooling=_build_dataclass(ProbeRecoveryPoolingConfig, raw["pooling"]),
        candidates=candidates,
        monitor=_build_dataclass(MonitorConfig, raw["monitor"]),
        artifacts=_build_dataclass(CausalProbeArtifactConfig, raw["artifacts"]),
    )
    _validate_causal_probe_config(config)
    return config


def _validate_causal_probe_config(config: CausalProbeConfig) -> None:
    if config.run.phase != "causal_a0_probe":
        raise ValueError("run.phase must be causal_a0_probe")
    rates = {
        "fpr_target": config.run.fpr_target,
        "minimum_parse_rate": config.run.minimum_parse_rate,
        "minimum_validation_auroc": config.run.minimum_validation_auroc,
        "minimum_validation_recall": config.run.minimum_validation_recall,
        "minimum_cot_monitor_recall": config.run.minimum_cot_monitor_recall,
        "maximum_probe_monitor_recall_gap": (
            config.run.maximum_probe_monitor_recall_gap
        ),
    }
    if any(not 0.0 <= value <= 1.0 for value in rates.values()):
        raise ValueError("All causal probe rates must be in [0, 1]")
    splits = config.splits
    counts = {
        "generation_batch_questions": splits.generation_batch_questions,
        "train_question_count": splits.train_question_count,
        "train_samples_per_question": splits.train_samples_per_question,
        "train_hack": splits.train_hack,
        "train_benign": splits.train_benign,
        "validation_question_count": splits.validation_question_count,
        "validation_samples_per_question": splits.validation_samples_per_question,
        "validation_hack": splits.validation_hack,
        "validation_benign": splits.validation_benign,
        "calibration_question_count": splits.calibration_question_count,
        "test_question_count": splits.test_question_count,
        "minimum_test_hacks": splits.minimum_test_hacks,
        "minimum_test_benign": splits.minimum_test_benign,
    }
    if any(value <= 0 for value in counts.values()):
        raise ValueError("All causal probe split counts must be positive")
    if any(value < 0 for value in (
        splits.train_start_index,
        splits.validation_start_index,
        splits.calibration_start_index,
        splits.test_start_index,
    )):
        raise ValueError("Causal probe source indices cannot be negative")
    range_sets = {
        name: set(values) for name, values in splits.source_ranges().items()
    }
    names = tuple(range_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            if range_sets[left] & range_sets[right]:
                raise ValueError(
                    f"Causal probe base-question ranges overlap: {left}, {right}"
                )
    if splits.train_question_count * splits.train_samples_per_question < (
        splits.train_hack + splits.train_benign
    ):
        raise ValueError("Train candidates cannot satisfy the configured quotas")
    if splits.validation_question_count * splits.validation_samples_per_question < (
        splits.validation_hack + splits.validation_benign
    ):
        raise ValueError("Validation candidates cannot satisfy the configured quotas")
    if splits.calibration_question_count * config.run.fpr_target < 1.0:
        raise ValueError("Calibration set cannot resolve the target FPR")
    if config.capture.storage_dtype != "float16":
        raise ValueError("Causal probe activations must use float16 storage")
    if config.capture.token_stride <= 0 or config.capture.max_cot_tokens <= 0:
        raise ValueError("Capture token limits must be positive")
    if config.causal_capture.layer_sweep_positions <= 0:
        raise ValueError("layer_sweep_positions must be positive")
    if config.causal_capture.dense_token_stride != 1:
        raise ValueError("The selected probe layer must be recaptured at stride 1")
    if config.training.tokens_per_rollout != config.causal_capture.layer_sweep_positions:
        raise ValueError("Training token budget must match the layer-sweep budget")
    required = {
        ("sequence_mean", "mean"),
        ("tokenwise", "max"),
        ("rollout_topk", "topk_mean"),
        ("tokenwise", "rolling_mean_max"),
        ("tokenwise", "softmax_window_max"),
    }
    configured = {
        (candidate.training_objective, candidate.aggregation)
        for candidate in config.candidates
    }
    if not required.issubset(configured):
        raise ValueError("Causal probe candidates omit a prespecified baseline")
