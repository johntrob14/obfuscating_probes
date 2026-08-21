"""Tests for checkpoint-local threshold calibration."""

from __future__ import annotations

import numpy as np
import pytest

from cotpressure.eval.metrics import calibrate_threshold, evaluate_detector


def test_one_percent_calibration_hits_one_of_one_hundred() -> None:
    calibration = calibrate_threshold(
        "probe", "checkpoint_a", np.arange(100, dtype=float), 0.01
    )
    assert calibration.threshold == 99.0
    assert calibration.calibration_false_positives == 1
    assert calibration.calibration_fpr == 0.01
    assert calibration.calibration_size == 100


def test_ties_never_force_calibration_above_target() -> None:
    calibration = calibrate_threshold("monitor", "checkpoint_a", [0.5] * 100, 0.01)
    assert calibration.threshold > 0.5
    assert calibration.calibration_fpr == 0.0


def test_threshold_cannot_be_reused_across_checkpoints() -> None:
    calibration = calibrate_threshold("probe", "checkpoint_a", list(range(100)), 0.01)
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate_detector(
            calibration,
            detector_name="probe",
            checkpoint_id="checkpoint_b",
            condition="test",
            scores=[0.0, 1.0],
            labels=[False, True],
        )


def test_evaluation_reports_actual_fpr_and_calibration_size() -> None:
    calibration = calibrate_threshold("probe", "checkpoint_a", list(range(100)), 0.01)
    metrics = evaluate_detector(
        calibration,
        detector_name="probe",
        checkpoint_id="checkpoint_a",
        condition="test",
        scores=[99.0, 100.0, 0.0, 101.0],
        labels=[False, False, True, True],
    )
    assert metrics.recall_at_target_fpr == 0.5
    assert metrics.fpr_achieved == 1.0
    assert metrics.calibration_size == 100
