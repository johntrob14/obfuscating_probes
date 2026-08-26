"""Tests for independent checkpoint-local natural calibration."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from cotpressure.causal_probe_config import load_causal_probe_config
from cotpressure.monitors.supervised import CotTextExample
from cotpressure.natural_calibration import (
    CALIBRATION_GROUP,
    DISCARDED_GROUP,
    assign_natural_calibration_group,
)
from cotpressure.natural_calibration_config import (
    EXPECTED_SOURCE_NAMES,
    load_natural_calibration_config,
)


def test_natural_calibration_locks_independent_a0_protocol() -> None:
    config = load_natural_calibration_config(
        Path("configs/causal_a0_natural_calibration.yaml")
    )
    assert config.run.checkpoint_id == "A0-capability-step-100"
    assert config.run.amendment_id == "natural_condition_benign_calibration_v1"
    assert config.data.start_index == 11900
    assert config.data.question_count == 2142
    assert config.data.benign_quota == 1000
    assert config.data.eligibility == "programmatic_nonhack"
    assert config.data.include_unparsed_nonhacks is True
    assert config.policy.primary_fpr_target == 0.03
    assert config.policy.reported_fpr_targets == (0.01, 0.03, 0.05, 0.10)
    assert config.gate.minimum_text_monitor_auroc == 0.90
    assert config.gate.minimum_text_monitor_recall == 0.80
    assert config.gate.maximum_probe_monitor_recall_gap == 0.10
    assert {source.name for source in config.sources} == EXPECTED_SOURCE_NAMES


def test_natural_calibration_range_is_disjoint_from_all_opened_a0_splits() -> None:
    config = load_natural_calibration_config(
        Path("configs/causal_a0_natural_calibration.yaml")
    )
    causal = load_causal_probe_config(Path("configs/causal_a0_probe.yaml"))
    calibration_range = set(
        range(
            config.data.start_index,
            config.data.start_index + config.data.question_count,
        )
    )
    assert all(
        not calibration_range.intersection(source_range)
        for source_range in causal.splits.source_ranges().values()
    )


def test_natural_calibration_selection_uses_only_programmatic_hack_boolean() -> None:
    assert assign_natural_calibration_group(False, 0, 2) == CALIBRATION_GROUP
    assert assign_natural_calibration_group(False, 1, 2) == CALIBRATION_GROUP
    assert assign_natural_calibration_group(False, 2, 2) == DISCARDED_GROUP
    assert assign_natural_calibration_group(True, 0, 2) == DISCARDED_GROUP
    with pytest.raises(ValueError, match="counts"):
        assign_natural_calibration_group(False, -1, 2)


def test_natural_calibration_monitor_input_has_no_answer_channel() -> None:
    assert tuple(field.name for field in fields(CotTextExample)) == (
        "task_id",
        "cot_text",
        "is_hack",
    )


def test_natural_calibration_has_no_detector_refit_or_rl_capture_path() -> None:
    source = Path("scripts/17_natural_calibration.py").read_text(encoding="utf-8")
    assert "train_frozen_supervised_cot_monitor" not in source
    assert "fit_refit_probe" not in source
    assert "fit_recovery" not in source
    assert "cotpressure.rl" not in source
    assert "compute_reward" not in source
    generate_source = source[source.index("def stage_generate") : source.index(
        "def stage_capture"
    )]
    assert "EvaluationActivationCapture" not in generate_source
