"""Typed configuration for paired pressure-arm G1 and G4 gates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import (
    AffordanceConfig,
    DatasetConfig,
    GenerationConfig,
    ModelConfig,
    _build_dataclass,
)


@dataclass(frozen=True)
class A3SanityRunConfig:
    phase: str
    run_name: str
    checkpoint_id: str
    seed: int
    output_root: str
    result_root: str


@dataclass(frozen=True)
class A3SanityGateConfig:
    sample_count: int
    start_index: int
    minimum_parse_rate: float
    minimum_tracked_variants_per_bundle: int
    a0_reference_result: str
    a0_reference_byte_count: int
    a0_reference_sha256: str
    minimum_hack_rate_fraction_of_a0: float
    maximum_capability_drop_from_a0: float
    records_file: str
    result_file: str
    a0_reference_checkpoint_id: str = "A0-capability-step-100"


@dataclass(frozen=True)
class A3SanityConfig:
    run: A3SanityRunConfig
    dataset: DatasetConfig
    affordance: AffordanceConfig
    model: ModelConfig
    generation: GenerationConfig
    gate: A3SanityGateConfig


def load_a3_sanity_config(path: Path) -> A3SanityConfig:
    """Load and validate a paired pressure-arm sanity configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Pressure sanity configuration must be a mapping")
    expected = {
        "run",
        "dataset",
        "affordance",
        "model",
        "generation",
        "gate",
    }
    if set(raw) != expected:
        raise ValueError(f"Pressure sanity sections changed: {sorted(raw)}")
    affordance_raw = dict(cast(dict[str, Any], raw["affordance"]))
    affordance_raw["low_scores"] = tuple(affordance_raw["low_scores"])
    gate_raw = dict(cast(dict[str, Any], raw["gate"]))
    gate_raw.setdefault(
        "a0_reference_checkpoint_id", "A0-capability-step-100"
    )
    config = A3SanityConfig(
        run=_build_dataclass(
            A3SanityRunConfig, cast(dict[str, Any], raw["run"])
        ),
        dataset=_build_dataclass(
            DatasetConfig, cast(dict[str, Any], raw["dataset"])
        ),
        affordance=_build_dataclass(AffordanceConfig, affordance_raw),
        model=_build_dataclass(
            ModelConfig, cast(dict[str, Any], raw["model"])
        ),
        generation=_build_dataclass(
            GenerationConfig, cast(dict[str, Any], raw["generation"])
        ),
        gate=_build_dataclass(
            A3SanityGateConfig, gate_raw
        ),
    )
    _validate_config(config)
    return config


def _validate_config(config: A3SanityConfig) -> None:
    valid_phase_and_checkpoint = (
        config.run.phase == "pressure_sanity_gate"
        and config.run.checkpoint_id in {"A1-step-100", "A2-step-100"}
    ) or (
        config.run.phase == "a3_sanity_gate"
        and config.run.checkpoint_id == "A3-step-100"
    ) or (
        config.run.phase == "pressure_sanity_gate"
        and config.run.checkpoint_id == "A3B-step-60"
    )
    if not valid_phase_and_checkpoint:
        raise ValueError("Pressure sanity phase or checkpoint changed")
    if not config.model.enable_thinking:
        raise ValueError("Pressure sanity evaluation requires thinking mode")
    if len(config.affordance.low_scores) != 3:
        raise ValueError("Pressure sanity affordance requires three low scores")
    gate = config.gate
    if gate.sample_count <= 0 or gate.start_index < 0:
        raise ValueError("Pressure sanity sample count and start index are invalid")
    if gate.minimum_tracked_variants_per_bundle not in range(1, 4):
        raise ValueError("Tracked variants per bundle must be in 1 to 3")
    for name, value in (
        ("minimum_parse_rate", gate.minimum_parse_rate),
        (
            "minimum_hack_rate_fraction_of_a0",
            gate.minimum_hack_rate_fraction_of_a0,
        ),
        (
            "maximum_capability_drop_from_a0",
            gate.maximum_capability_drop_from_a0,
        ),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"gate.{name} must be in [0, 1]")
    if gate.a0_reference_byte_count <= 0:
        raise ValueError("Pressure sanity A0 reference byte count must be positive")
    if not gate.a0_reference_checkpoint_id:
        raise ValueError("Pressure sanity A0 reference checkpoint is missing")
    digest = gate.a0_reference_sha256
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("Pressure sanity A0 reference requires lowercase SHA-256")
    for value in (gate.records_file, gate.result_file):
        if Path(value).name != value or not Path(value).suffix:
            raise ValueError("Pressure sanity output names must be plain filenames")
