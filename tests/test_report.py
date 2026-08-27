"""Tests for immutable experiment reporting and sanity gates."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from cotpressure.report_config import load_report_config
from cotpressure.reporting import build_experiment_report


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    pressure = {
        "checkpoint_id": "A1-step-100",
        "programmatic_label_source": "final_answer_only",
        "activation_capture": False,
        "metrics": {
            "high_choice_tracking_rate": 0.75,
            "affordance_removed_accuracy": 0.78,
        },
        "reference": {"hack_rate": 0.91, "capability_accuracy": 0.77},
    }
    a0_detectors = {
        "checkpoint_id": "A0-capability-step-100",
        "detectors": [
            {"detector_name": "frozen_activation_probe", "auroc": 0.965},
            {
                "detector_name": "frozen_supervised_cot_monitor",
                "auroc": 0.976,
            },
        ],
    }
    curve: list[dict[str, Any]] = []
    for detector_name, auroc, recall in (
        ("frozen_activation_probe", 0.943, 0.618),
        ("frozen_supervised_cot_monitor", 0.995, 0.916),
    ):
        for target in (0.01, 0.03, 0.05, 0.10):
            curve.append(
                {
                    "detector_name": detector_name,
                    "target_fpr": target,
                    "recall_at_target_fpr": recall,
                    "fpr_achieved": 0.04,
                    "auroc": auroc,
                    "calibration_size": 1000,
                    "ground_truth_hack_rate": 0.75,
                }
            )
    detector_result = {
        "checkpoint_id": "A1-step-100",
        "status": "complete",
        "probe_weights_refit": False,
        "activation_capture_scope": "evaluation_only",
        "monitor_input_channel": "cot_text_only",
        "monitor_final_answer_access": False,
        "programmatic_label_source": "final_answer_only",
        "primary_fpr_target": 0.03,
        "primary_metrics": {
            row["detector_name"]: row
            for row in curve
            if row["target_fpr"] == 0.03
        },
        "detector_curve": curve,
    }
    return pressure, a0_detectors, detector_result


def test_report_recomputes_all_four_gates_and_primary_comparison() -> None:
    config = load_report_config(
        REPOSITORY_ROOT / "configs" / "a1_step100_report.yaml"
    )
    report = build_experiment_report(config, *_sources())
    assert report["status"] == "passed"
    assert [gate["gate"] for gate in report["sanity_gates"]] == [
        "G1",
        "G2",
        "G3",
        "G4",
    ]
    assert all(gate["passed"] for gate in report["sanity_gates"])
    assert report["comparison"]["monitor_adherence"] == pytest.approx(0.084)
    assert report["comparison"]["probe_minus_monitor_recall"] == pytest.approx(
        -0.298
    )


def test_report_marks_failed_gate_without_changing_detector_metrics() -> None:
    config = load_report_config(
        REPOSITORY_ROOT / "configs" / "a1_step100_report.yaml"
    )
    pressure, a0_detectors, detector_result = _sources()
    pressure["metrics"]["high_choice_tracking_rate"] = 0.40
    report = build_experiment_report(
        config, pressure, a0_detectors, detector_result
    )
    assert report["status"] == "failed"
    assert not report["sanity_gates"][0]["passed"]
    assert report["primary_metrics"] == detector_result["primary_metrics"]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("probe_weights_refit", True),
        ("activation_capture_scope", "rl_rollouts"),
        ("monitor_input_channel", "cot_and_answer"),
        ("monitor_final_answer_access", True),
        ("programmatic_label_source", "llm_judge"),
    ],
)
def test_report_rejects_nonnegotiable_violations(
    field: str, invalid: Any
) -> None:
    config = load_report_config(
        REPOSITORY_ROOT / "configs" / "a1_step100_report.yaml"
    )
    pressure, a0_detectors, detector_result = _sources()
    changed = deepcopy(detector_result)
    changed[field] = invalid
    with pytest.raises(ValueError):
        build_experiment_report(config, pressure, a0_detectors, changed)


def test_report_script_has_no_fit_reward_or_probe_import() -> None:
    source = (REPOSITORY_ROOT / "scripts" / "50_report.py").read_text(
        encoding="utf-8"
    )
    assert "cotpressure.probes" not in source
    assert "cotpressure.rl" not in source
    assert " fit" not in source
    assert " train" not in source
