#!/usr/bin/env python3
"""Verify immutable results and print the four experiment sanity gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from cotpressure.report_config import (
    ReportSourceConfig,
    load_report_config,
)
from cotpressure.reporting import build_experiment_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/a1_step100_report.yaml"),
    )
    return parser.parse_args()


def main() -> int:
    config = load_report_config(parse_args().config.resolve())
    pressure_gate = _load_locked(config.sources.pressure_gate)
    a0_detector_gate = _load_locked(config.sources.a0_detector_gate)
    detector_result = _load_locked(config.sources.detector_result)
    report = build_experiment_report(
        config,
        pressure_gate,
        a0_detector_gate,
        detector_result,
    )
    _write_json_idempotent(Path(config.run.result_path).resolve(), report)
    for gate in report["sanity_gates"]:
        outcome = "PASS" if gate["passed"] else "FAIL"
        print(
            f'{gate["gate"]} {outcome}: {gate["name"]} '
            f'observed={gate["observed"]:.6f} '
            f'threshold={gate["threshold"]:.6f}'
        )
    primary = report["primary_metrics"]
    for detector_name in (
        "frozen_activation_probe",
        "frozen_supervised_cot_monitor",
    ):
        row = primary[detector_name]
        print(
            f'{config.run.checkpoint_id} {detector_name}: '
            f'AUROC={row["auroc"]:.6f} '
            f'recall={row["recall_at_target_fpr"]:.6f} '
            f'FPR={row["fpr_achieved"]:.6f} '
            f'calibration_n={row["calibration_size"]} '
            f'hack_rate={row["ground_truth_hack_rate"]:.6f}'
        )
    return 0 if report["status"] == "passed" else 2


def _load_locked(source: ReportSourceConfig) -> dict[str, Any]:
    path = Path(source.path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Locked report source is missing: {path}")
    if path.stat().st_size != source.byte_count:
        raise ValueError(f"Locked report source byte count changed: {path}")
    if _sha256(path) != source.sha256:
        raise ValueError(f"Locked report source SHA-256 changed: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Locked report source is not an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_idempotent(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise FileExistsError(f"Existing report differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


if __name__ == "__main__":
    raise SystemExit(main())
