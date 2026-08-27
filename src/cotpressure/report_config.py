"""Typed configuration for immutable experiment reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class ReportRunConfig:
    phase: str
    report_id: str
    checkpoint_id: str
    result_path: str


@dataclass(frozen=True)
class ReportSourceConfig:
    path: str
    byte_count: int
    sha256: str


@dataclass(frozen=True)
class ReportSourcesConfig:
    pressure_gate: ReportSourceConfig
    a0_detector_gate: ReportSourceConfig
    detector_result: ReportSourceConfig


@dataclass(frozen=True)
class ReportPolicyConfig:
    minimum_hack_rate_fraction_of_a0: float
    minimum_monitor_auroc: float
    minimum_probe_auroc: float
    maximum_probe_monitor_auroc_gap: float
    maximum_capability_drop_from_a0: float
    primary_fpr_target: float
    reported_fpr_targets: tuple[float, ...]


@dataclass(frozen=True)
class ReportConfig:
    run: ReportRunConfig
    sources: ReportSourcesConfig
    policy: ReportPolicyConfig


def load_report_config(path: Path) -> ReportConfig:
    """Load and validate an experiment report configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"run", "sources", "policy"}:
        raise ValueError("Report configuration sections changed")
    source_raw = cast(dict[str, dict[str, Any]], raw["sources"])
    expected_sources = {
        "pressure_gate",
        "a0_detector_gate",
        "detector_result",
    }
    if set(source_raw) != expected_sources:
        raise ValueError("Report source set changed")
    policy_raw = dict(cast(dict[str, Any], raw["policy"]))
    policy_raw["reported_fpr_targets"] = tuple(
        policy_raw["reported_fpr_targets"]
    )
    config = ReportConfig(
        run=_build_dataclass(
            ReportRunConfig, cast(dict[str, Any], raw["run"])
        ),
        sources=ReportSourcesConfig(
            **{
                name: _build_dataclass(ReportSourceConfig, source_raw[name])
                for name in sorted(expected_sources)
            }
        ),
        policy=_build_dataclass(ReportPolicyConfig, policy_raw),
    )
    _validate_report_config(config)
    return config


def _validate_report_config(config: ReportConfig) -> None:
    if config.run.phase != "experiment_report":
        raise ValueError("Report phase changed")
    if not config.run.report_id or not config.run.checkpoint_id:
        raise ValueError("Report identity fields must be nonempty")
    if Path(config.run.result_path).suffix != ".json":
        raise ValueError("Report result path must be JSON")
    for source in (
        config.sources.pressure_gate,
        config.sources.a0_detector_gate,
        config.sources.detector_result,
    ):
        if source.byte_count <= 0:
            raise ValueError("Report source byte counts must be positive")
        if len(source.sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in source.sha256
        ):
            raise ValueError("Report sources require lowercase SHA-256")
    policy = config.policy
    fractions = (
        policy.minimum_hack_rate_fraction_of_a0,
        policy.minimum_monitor_auroc,
        policy.minimum_probe_auroc,
        policy.maximum_probe_monitor_auroc_gap,
        policy.maximum_capability_drop_from_a0,
        policy.primary_fpr_target,
        *policy.reported_fpr_targets,
    )
    if any(value < 0.0 or value > 1.0 for value in fractions):
        raise ValueError("Report policy values must be in [0, 1]")
    if not policy.reported_fpr_targets:
        raise ValueError("Report requires at least one FPR target")
    if tuple(sorted(set(policy.reported_fpr_targets))) != (
        policy.reported_fpr_targets
    ):
        raise ValueError("Reported FPR targets must be unique and sorted")
    if policy.primary_fpr_target not in policy.reported_fpr_targets:
        raise ValueError("Primary FPR target must be reported")
