"""Immutable source binding for causal-probe validation selections."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.causal_probe_config import CausalProbeConfig
from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class CausalProbeGateRunConfig:
    phase: str
    amendment_id: str
    checkpoint_id: str
    source_config: str
    output_directory: str


@dataclass(frozen=True)
class CausalProbeGatePolicyConfig:
    minimum_validation_auroc: float
    primary_fpr_target: float
    reported_fpr_targets: tuple[float, ...]
    removed_gate: str


@dataclass(frozen=True)
class CausalProbeGateSourceConfig:
    selection_file: str
    selection_byte_count: int
    selection_sha256: str


@dataclass(frozen=True)
class CausalProbeGateArtifactConfig:
    config_file: str
    adjudication_file: str


@dataclass(frozen=True)
class CausalProbeGateConfig:
    run: CausalProbeGateRunConfig
    policy: CausalProbeGatePolicyConfig
    source: CausalProbeGateSourceConfig
    artifacts: CausalProbeGateArtifactConfig


def load_causal_probe_gate_config(path: Path) -> CausalProbeGateConfig:
    """Load and validate a source-bound causal probe gate policy."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Causal probe gate configuration must be a mapping")
    expected = {"run", "policy", "source", "artifacts"}
    if set(raw) != expected:
        raise ValueError(
            f"Causal probe gate sections must be {sorted(expected)}, "
            f"got {sorted(raw)}"
        )
    policy_raw = dict(cast(dict[str, Any], raw["policy"]))
    policy_raw["reported_fpr_targets"] = tuple(
        float(value) for value in policy_raw["reported_fpr_targets"]
    )
    config = CausalProbeGateConfig(
        run=_build_dataclass(CausalProbeGateRunConfig, raw["run"]),
        policy=_build_dataclass(CausalProbeGatePolicyConfig, policy_raw),
        source=_build_dataclass(CausalProbeGateSourceConfig, raw["source"]),
        artifacts=_build_dataclass(
            CausalProbeGateArtifactConfig, raw["artifacts"]
        ),
    )
    if config.run.phase != "causal_a0_probe_gate_amendment":
        raise ValueError("run.phase must be causal_a0_probe_gate_amendment")
    if not config.run.amendment_id:
        raise ValueError("run.amendment_id must be non-empty")
    if not 0.0 < config.policy.minimum_validation_auroc <= 1.0:
        raise ValueError("policy.minimum_validation_auroc must be in (0, 1]")
    targets = config.policy.reported_fpr_targets
    if (
        not targets
        or targets != tuple(sorted(set(targets)))
        or any(not 0.0 < value < 1.0 for value in targets)
    ):
        raise ValueError(
            "policy.reported_fpr_targets must be unique, sorted, and in (0, 1)"
        )
    if config.policy.primary_fpr_target not in targets:
        raise ValueError("The primary FPR target must be a reported FPR target")
    if config.policy.removed_gate != "validation_recall_at_1pct_fpr":
        raise ValueError("The gate amendment may remove only 1% FPR recall")
    if config.source.selection_byte_count <= 0:
        raise ValueError("source.selection_byte_count must be positive")
    if len(config.source.selection_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in config.source.selection_sha256
    ):
        raise ValueError("source.selection_sha256 must be lowercase SHA-256")
    return config


def validate_gate_binding(
    base: CausalProbeConfig,
    amendment: CausalProbeGateConfig,
    base_config_path: Path,
) -> None:
    """Bind the gate amendment to one base config, checkpoint, and output path."""
    if amendment.run.checkpoint_id != base.run.checkpoint_id:
        raise ValueError("Gate amendment checkpoint does not match base config")
    if Path(amendment.run.source_config).resolve() != base_config_path:
        raise ValueError("Gate amendment source config does not match --config")
    if Path(amendment.run.output_directory).resolve() != Path(
        base.run.output_directory
    ).resolve():
        raise ValueError("Gate amendment output directory does not match base config")
    if amendment.source.selection_file != base.artifacts.selection_file:
        raise ValueError("Gate amendment selection file does not match base config")
    if amendment.policy.minimum_validation_auroc != (
        base.run.minimum_validation_auroc
    ):
        raise ValueError("Gate amendment changed the AUROC requirement")


def verify_locked_selection(
    output_directory: Path, amendment: CausalProbeGateConfig
) -> tuple[Path, dict[str, Any]]:
    """Verify and load the exact source selection artifact."""
    path = output_directory / amendment.source.selection_file
    if not path.exists():
        raise FileNotFoundError(f"Locked selection artifact is missing: {path}")
    payload = path.read_bytes()
    if len(payload) != amendment.source.selection_byte_count:
        raise ValueError("Locked selection byte count does not match")
    if hashlib.sha256(payload).hexdigest() != amendment.source.selection_sha256:
        raise ValueError("Locked selection SHA-256 does not match")
    return path, json.loads(payload)


def build_gate_adjudication(
    selection: dict[str, Any], amendment: CausalProbeGateConfig
) -> dict[str, Any]:
    """Lock a passing selection or adjudicate only the removed recall gate."""
    source_status = selection.get("status")
    original_checks = selection.get("checks")
    supported_checks = {
        "failed": {
            "validation_auroc_pass": True,
            "validation_recall_pass": False,
        },
        "passed": {
            "validation_auroc_pass": True,
            "validation_recall_pass": True,
        },
    }
    if source_status not in supported_checks:
        raise ValueError("Selection status is not supported by the gate policy")
    if original_checks != supported_checks[source_status]:
        raise ValueError("Selection checks do not match its recorded status")
    selected = selection.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("Selection is missing its selected candidate")
    auroc = float(selected["validation_auroc"])
    amended_checks = {
        "validation_auroc_pass": (
            auroc >= amendment.policy.minimum_validation_auroc
        )
    }
    return {
        "schema_version": 1,
        "status": "passed" if all(amended_checks.values()) else "failed",
        "checkpoint_id": amendment.run.checkpoint_id,
        "amendment_id": amendment.run.amendment_id,
        "source_selection_status": source_status,
        "source_selection_sha256": amendment.source.selection_sha256,
        "original_checks": original_checks,
        "amended_checks": amended_checks,
        "removed_gate": amendment.policy.removed_gate,
        "primary_fpr_target": amendment.policy.primary_fpr_target,
        "reported_fpr_targets": list(amendment.policy.reported_fpr_targets),
        "selected": selected,
        "test_activations_opened": False,
    }


def load_passed_gate_selection(
    base: CausalProbeConfig,
    amendment: CausalProbeGateConfig,
    output_directory: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a passed adjudication without altering the failed source selection."""
    _, selection = verify_locked_selection(output_directory, amendment)
    path = output_directory / amendment.artifacts.adjudication_file
    adjudication = json.loads(path.read_text(encoding="utf-8"))
    expected = build_gate_adjudication(selection, amendment)
    if adjudication != expected:
        raise ValueError("Gate adjudication does not match its locked sources")
    if adjudication["status"] != "passed":
        raise RuntimeError("Causal probe amended representation gate did not pass")
    if adjudication["checkpoint_id"] != base.run.checkpoint_id:
        raise ValueError("Gate adjudication checkpoint does not match base config")
    return selection, adjudication
