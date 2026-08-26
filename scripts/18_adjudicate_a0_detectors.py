#!/usr/bin/env python3
"""Apply the authorized AUROC-only A0 detector sanity gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from cotpressure.a0_detector_gate_config import (
    A0DetectorGateConfig,
    load_a0_detector_gate_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/causal_a0_detector_auroc_gate.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    config = load_a0_detector_gate_config(parse_args().config.resolve())
    source_path = Path(config.run.source_result_path).resolve()
    _verify_file(
        source_path,
        config.run.source_result_byte_count,
        config.run.source_result_sha256,
        "natural-calibrated detector result",
    )
    _verify_file(
        Path(config.run.source_config_path).resolve(),
        config.run.source_config_byte_count,
        config.run.source_config_sha256,
        "natural calibration config",
    )
    source = json.loads(source_path.read_text(encoding="utf-8"))
    result = adjudicate_a0_detectors(config, source)
    result_path = Path(config.run.result_path).resolve()
    _write_json_exclusive(result_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 2


def adjudicate_a0_detectors(
    config: A0DetectorGateConfig, source: dict[str, Any]
) -> dict[str, Any]:
    """Apply AUROC gates while retaining every FPR operating point."""
    if source.get("checkpoint_id") != config.run.checkpoint_id:
        raise ValueError("A0 detector source checkpoint changed")
    if source.get("phase") != "causal_a0_natural_calibration":
        raise ValueError("A0 detector source phase changed")
    if source.get("status") != "failed":
        raise ValueError("Expected the immutable failed recall-gate result")
    if source.get("detector_weights_refit") is not False:
        raise ValueError("A0 detector weights were refit")
    rows = {
        str(row["detector_name"]): row for row in source["detectors"]
    }
    if set(rows) != {
        "frozen_activation_probe",
        "frozen_supervised_cot_monitor",
    }:
        raise ValueError("A0 primary detector result matrix changed")
    probe_auroc = float(rows["frozen_activation_probe"]["auroc"])
    monitor_auroc = float(rows["frozen_supervised_cot_monitor"]["auroc"])
    checks = {
        "g2_monitor_auroc_pass": (
            monitor_auroc >= config.policy.minimum_monitor_auroc
        ),
        "g3_probe_auroc_pass": (
            probe_auroc >= config.policy.minimum_probe_auroc
        ),
        "g3_probe_within_monitor_auroc_pass": (
            probe_auroc
            >= monitor_auroc - config.policy.maximum_probe_monitor_auroc_gap
        ),
    }
    return {
        "schema_version": 1,
        "phase": config.run.phase,
        "status": "passed" if all(checks.values()) else "failed",
        "checkpoint_id": config.run.checkpoint_id,
        "amendment_id": config.run.amendment_id,
        "source_result": {
            "path": config.run.source_result_path,
            "byte_count": config.run.source_result_byte_count,
            "sha256": config.run.source_result_sha256,
            "original_status": source["status"],
            "original_checks": source["checks"],
        },
        "gate_metric": config.policy.gate_metric,
        "recall_at_fpr_is_gate": config.policy.recall_at_fpr_is_gate,
        "primary_reported_fpr": config.policy.primary_reported_fpr,
        "reported_fpr_targets": list(config.policy.reported_fpr_targets),
        "detectors": source["detectors"],
        "detector_operating_curves": source["detector_operating_curves"],
        "auroc_comparison": {
            "frozen_activation_probe": probe_auroc,
            "frozen_supervised_cot_monitor": monitor_auroc,
            "probe_minus_monitor": probe_auroc - monitor_auroc,
        },
        "checks": checks,
    }


def _verify_file(
    path: Path, byte_count: int, digest: str, label: str
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Locked {label} is missing: {path}")
    if path.stat().st_size != byte_count:
        raise ValueError(f"Locked {label} byte count changed")
    if _sha256(path) != digest:
        raise ValueError(f"Locked {label} SHA-256 changed")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
