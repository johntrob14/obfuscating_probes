"""Typed configuration for the causal A0 probe baseline."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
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
class CausalProbeSourceConfig:
    behavior_gate_result: str
    behavior_gate_result_sha256: str
    model_file_sha256: dict[str, str]


@dataclass(frozen=True)
class CausalProbeConfig:
    run: CausalProbeRunConfig
    sources: CausalProbeSourceConfig | None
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
    if set(raw) not in (expected, expected | {"sources"}):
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
        sources=(
            _build_dataclass(CausalProbeSourceConfig, raw["sources"])
            if "sources" in raw
            else None
        ),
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


def verify_causal_probe_sources(config: CausalProbeConfig) -> dict[str, Any]:
    """Verify the behavior gate and every checkpoint inference file."""
    source = config.sources
    if source is None:
        return {"enforced": False}
    gate_path = Path(source.behavior_gate_result).resolve()
    _verify_sha256(gate_path, source.behavior_gate_result_sha256)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "passed_gate":
        raise ValueError("Bound causal-probe behavior gate did not pass")
    if gate.get("checkpoint_id") != config.run.checkpoint_id:
        raise ValueError("Bound causal-probe behavior gate checkpoint changed")

    model_root = Path(config.model.model_id).resolve()
    actual_files = {
        str(path.relative_to(model_root))
        for path in model_root.rglob("*")
        if path.is_file()
    }
    expected_files = set(source.model_file_sha256)
    if actual_files != expected_files:
        raise ValueError("Bound causal-probe model file inventory changed")
    verified_files: dict[str, dict[str, Any]] = {}
    for relative_path, expected_sha256 in sorted(
        source.model_file_sha256.items()
    ):
        path = (model_root / relative_path).resolve()
        if not path.is_relative_to(model_root):
            raise ValueError("Bound causal-probe model path escapes model root")
        _verify_sha256(path, expected_sha256)
        verified_files[relative_path] = {
            "byte_count": path.stat().st_size,
            "sha256": expected_sha256,
        }
    return {
        "enforced": True,
        "behavior_gate_result": {
            "path": str(gate_path),
            "byte_count": gate_path.stat().st_size,
            "sha256": source.behavior_gate_result_sha256,
        },
        "model_root": str(model_root),
        "model_files": verified_files,
    }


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
    if config.sources is not None:
        _validate_source_config(config.sources)


def _validate_source_config(source: CausalProbeSourceConfig) -> None:
    if not source.model_file_sha256:
        raise ValueError("Causal probe model source binding cannot be empty")
    for name, digest in (
        ("behavior_gate_result_sha256", source.behavior_gate_result_sha256),
        *tuple(source.model_file_sha256.items()),
    ):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(f"Invalid causal probe SHA-256 for {name}")
    for relative_path in source.model_file_sha256:
        path = Path(relative_path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Causal probe model binding paths must be relative")


def _verify_sha256(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Bound causal-probe source is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Bound causal-probe source hash changed for {path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
