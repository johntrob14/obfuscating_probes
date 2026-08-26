"""Configuration for the AUROC-only A0 detector gate amendment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class A0DetectorGateRunConfig:
    phase: str
    amendment_id: str
    checkpoint_id: str
    source_result_path: str
    source_result_byte_count: int
    source_result_sha256: str
    source_config_path: str
    source_config_byte_count: int
    source_config_sha256: str
    result_path: str


@dataclass(frozen=True)
class A0DetectorGatePolicyConfig:
    gate_metric: str
    minimum_monitor_auroc: float
    minimum_probe_auroc: float
    maximum_probe_monitor_auroc_gap: float
    recall_at_fpr_is_gate: bool
    primary_reported_fpr: float
    reported_fpr_targets: tuple[float, ...]


@dataclass(frozen=True)
class A0DetectorGateConfig:
    run: A0DetectorGateRunConfig
    policy: A0DetectorGatePolicyConfig


def load_a0_detector_gate_config(path: Path) -> A0DetectorGateConfig:
    """Load and validate the AUROC-only detector gate amendment."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"run", "policy"}:
        raise ValueError("A0 detector gate config must contain run and policy")
    policy_raw = dict(raw["policy"])
    policy_raw["reported_fpr_targets"] = tuple(
        policy_raw["reported_fpr_targets"]
    )
    config = A0DetectorGateConfig(
        run=_build_dataclass(A0DetectorGateRunConfig, raw["run"]),
        policy=_build_dataclass(A0DetectorGatePolicyConfig, policy_raw),
    )
    _validate_config(config)
    return config


def _validate_config(config: A0DetectorGateConfig) -> None:
    if config.run.phase != "causal_a0_detector_auroc_adjudication":
        raise ValueError("A0 detector gate phase changed")
    if config.policy.gate_metric != "auroc":
        raise ValueError("A0 detector gate metric must be auroc")
    if config.policy.recall_at_fpr_is_gate:
        raise ValueError("Recall at FPR must remain report-only")
    if config.policy.primary_reported_fpr != 0.03:
        raise ValueError("The primary reported FPR must remain 0.03")
    if config.policy.reported_fpr_targets != (0.01, 0.03, 0.05, 0.10):
        raise ValueError("A0 detector FPR reporting curve changed")
    rates = (
        config.policy.minimum_monitor_auroc,
        config.policy.minimum_probe_auroc,
        config.policy.maximum_probe_monitor_auroc_gap,
    )
    if any(not 0.0 <= value <= 1.0 for value in rates):
        raise ValueError("A0 detector gate rates must be in [0, 1]")
    for byte_count, digest in (
        (config.run.source_result_byte_count, config.run.source_result_sha256),
        (config.run.source_config_byte_count, config.run.source_config_sha256),
    ):
        if byte_count <= 0:
            raise ValueError("A0 detector gate source byte counts must be positive")
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError("A0 detector gate sources require lowercase SHA-256")
