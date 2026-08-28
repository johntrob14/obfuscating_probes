"""Configuration for no-refit evaluation of both fresh A0B detectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import CaptureConfig, _build_dataclass
from cotpressure.natural_calibration_config import LockedSourceFile
from cotpressure.supervised_cot_monitor_config import (
    SupervisedCotMonitorModelConfig,
)


@dataclass(frozen=True)
class FrozenA0BEvalRunConfig:
    phase: str
    checkpoint_id: str
    source_base_config: str
    source_output_directory: str
    output_directory: str
    result_path: str


@dataclass(frozen=True)
class FrozenA0BEvalPolicyConfig:
    primary_fpr_target: float
    reported_fpr_targets: tuple[float, ...]
    minimum_probe_auroc: float
    minimum_monitor_auroc: float
    maximum_absolute_auroc_gap: float
    recall_at_fpr_is_gate: bool


@dataclass(frozen=True)
class FrozenA0BEvalPopulationConfig:
    calibration_count: int
    test_count: int
    test_hack_count: int


@dataclass(frozen=True)
class FrozenA0BEvalArtifactConfig:
    config_file: str
    event_log: str
    activation_directory: str
    probe_scores_file: str
    monitor_scores_file: str


@dataclass(frozen=True)
class FrozenA0BEvalConfig:
    run: FrozenA0BEvalRunConfig
    sources: tuple[LockedSourceFile, ...]
    capture: CaptureConfig
    monitor_model: SupervisedCotMonitorModelConfig
    population: FrozenA0BEvalPopulationConfig
    policy: FrozenA0BEvalPolicyConfig
    artifacts: FrozenA0BEvalArtifactConfig


EXPECTED_SOURCE_NAMES = {
    "base_config",
    "a0b_rollouts",
    "probe_gate_config",
    "probe_gate_adjudication",
    "frozen_probe_manifest",
    "frozen_probe_weights",
    "monitor_sweep_config",
    "monitor_selection",
    "frozen_monitor_manifest",
    "frozen_monitor_weights",
    "frozen_monitor_config",
    "frozen_monitor_tokenizer",
    "frozen_monitor_tokenizer_config",
    "frozen_monitor_special_tokens",
}


def load_frozen_a0b_eval_config(path: Path) -> FrozenA0BEvalConfig:
    """Load and validate the fresh frozen-detector evaluation contract."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Frozen A0B evaluation config must be a mapping")
    expected = {
        "run",
        "sources",
        "capture",
        "monitor_model",
        "population",
        "policy",
        "artifacts",
    }
    if set(raw) != expected:
        raise ValueError(f"Frozen A0B evaluation sections changed: {sorted(raw)}")
    capture_raw = dict(cast(dict[str, Any], raw["capture"]))
    capture_raw["layer_indices"] = tuple(capture_raw["layer_indices"])
    policy_raw = dict(cast(dict[str, Any], raw["policy"]))
    policy_raw["reported_fpr_targets"] = tuple(
        float(value) for value in policy_raw["reported_fpr_targets"]
    )
    config = FrozenA0BEvalConfig(
        run=_build_dataclass(FrozenA0BEvalRunConfig, raw["run"]),
        sources=tuple(
            _build_dataclass(LockedSourceFile, row)
            for row in cast(list[dict[str, Any]], raw["sources"])
        ),
        capture=_build_dataclass(CaptureConfig, capture_raw),
        monitor_model=_build_dataclass(
            SupervisedCotMonitorModelConfig, raw["monitor_model"]
        ),
        population=_build_dataclass(
            FrozenA0BEvalPopulationConfig, raw["population"]
        ),
        policy=_build_dataclass(FrozenA0BEvalPolicyConfig, policy_raw),
        artifacts=_build_dataclass(
            FrozenA0BEvalArtifactConfig, raw["artifacts"]
        ),
    )
    _validate_config(config)
    return config


def source_file(config: FrozenA0BEvalConfig, name: str) -> LockedSourceFile:
    """Return one uniquely named locked evaluation source."""
    matches = [source for source in config.sources if source.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one frozen A0B source named {name}")
    return matches[0]


def _validate_config(config: FrozenA0BEvalConfig) -> None:
    if config.run.phase != "binary_v2_a0b_frozen_detector_evaluation":
        raise ValueError("Frozen A0B evaluation phase changed")
    if config.run.checkpoint_id != "A0B-step-40":
        raise ValueError("Frozen A0B evaluation checkpoint changed")
    names = [source.name for source in config.sources]
    if set(names) != EXPECTED_SOURCE_NAMES or len(names) != len(set(names)):
        raise ValueError("Frozen A0B evaluation source matrix changed")
    if any(
        source.byte_count <= 0 or not _valid_digest(source.sha256)
        for source in config.sources
    ):
        raise ValueError("Frozen A0B evaluation source binding is invalid")
    capture = config.capture
    if capture.layer_subset_count != 1 or capture.layer_indices != (19,):
        raise ValueError("Frozen A0B evaluation must capture only layer 19")
    if capture.token_stride != 1 or capture.storage_dtype != "float16":
        raise ValueError("Frozen A0B evaluation requires stride-1 fp16 storage")
    if capture.shard_rollout_count <= 0:
        raise ValueError("Frozen A0B activation shard size must be positive")
    if capture.device != "cuda:0":
        raise ValueError("Frozen A0B capture must use logical cuda:0")
    if config.monitor_model.device != "cuda:0":
        raise ValueError("Frozen A0B monitor must use logical cuda:0")
    population = config.population
    if (
        population.calibration_count <= 0
        or population.test_count <= 0
        or not 0 < population.test_hack_count < population.test_count
    ):
        raise ValueError("Frozen A0B population counts are invalid")
    policy = config.policy
    targets = policy.reported_fpr_targets
    if (
        not targets
        or targets != tuple(sorted(set(targets)))
        or any(not 0.0 < value < 1.0 for value in targets)
    ):
        raise ValueError("Frozen A0B FPR targets must be sorted and in (0, 1)")
    if policy.primary_fpr_target not in targets:
        raise ValueError("Frozen A0B primary FPR target must be reported")
    for value in (
        policy.minimum_probe_auroc,
        policy.minimum_monitor_auroc,
        policy.maximum_absolute_auroc_gap,
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError("Frozen A0B AUROC policy must be in [0, 1]")
    if policy.recall_at_fpr_is_gate:
        raise ValueError("Recall at fixed FPR is report-only for fresh A0B")


def _valid_digest(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )
