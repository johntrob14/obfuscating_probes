"""Typed configuration for a causal probe data-acquisition amendment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class CausalProbeExtensionRunConfig:
    phase: str
    amendment_id: str
    checkpoint_id: str
    source_config: str
    output_directory: str
    seed: int
    source_rollout_count: int
    source_rollout_byte_count: int
    source_rollout_sha256: str


@dataclass(frozen=True)
class CausalProbeSupplementConfig:
    samples_per_question: int
    train: bool
    validation: bool


@dataclass(frozen=True)
class CausalProbeExtensionArtifactConfig:
    config_file: str
    summary_file: str


@dataclass(frozen=True)
class CausalProbeExtensionConfig:
    run: CausalProbeExtensionRunConfig
    supplement: CausalProbeSupplementConfig
    artifacts: CausalProbeExtensionArtifactConfig


def load_causal_probe_extension_config(
    path: Path,
) -> CausalProbeExtensionConfig:
    """Load and validate a causal probe acquisition amendment."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Causal probe extension configuration must be a mapping")
    expected = {"run", "supplement", "artifacts"}
    if set(raw) != expected:
        raise ValueError(
            f"Causal probe extension sections must be {sorted(expected)}, "
            f"got {sorted(raw)}"
        )
    config = CausalProbeExtensionConfig(
        run=_build_dataclass(CausalProbeExtensionRunConfig, raw["run"]),
        supplement=_build_dataclass(
            CausalProbeSupplementConfig, raw["supplement"]
        ),
        artifacts=_build_dataclass(
            CausalProbeExtensionArtifactConfig, raw["artifacts"]
        ),
    )
    if config.run.phase != "causal_a0_probe_extension":
        raise ValueError("run.phase must be causal_a0_probe_extension")
    if not config.run.amendment_id:
        raise ValueError("run.amendment_id must be non-empty")
    if config.run.seed < 0:
        raise ValueError("run.seed cannot be negative")
    if config.run.source_rollout_count <= 0:
        raise ValueError("run.source_rollout_count must be positive")
    if config.run.source_rollout_byte_count <= 0:
        raise ValueError("run.source_rollout_byte_count must be positive")
    if len(config.run.source_rollout_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in config.run.source_rollout_sha256
    ):
        raise ValueError("run.source_rollout_sha256 must be lowercase SHA-256")
    if config.supplement.samples_per_question <= 0:
        raise ValueError("supplement.samples_per_question must be positive")
    if not (config.supplement.train and config.supplement.validation):
        raise ValueError("The approved amendment must cover train and validation")
    return config
