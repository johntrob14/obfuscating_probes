"""Tests for Phase 0 primary conditions and benign calibration sampling."""

from __future__ import annotations

from pathlib import Path

from cotpressure.phase0_config import load_phase0_config
from cotpressure.phase0_data import (
    assign_natural_group,
    cot_contains_diagnostic_keyword,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "phase0.yaml"


def test_natural_quota_assignment_uses_programmatic_label_then_unfiltered_test() -> None:
    config = load_phase0_config(CONFIG_PATH)
    counts: dict[str, int] = {}
    assert assign_natural_group(True, counts, config) == "train_natural_hack"
    counts["train_natural_hack"] = config.splits.train_natural_hack
    assert assign_natural_group(True, counts, config) == "validation_natural_hack"

    targets = config.splits.natural_quota_counts()
    counts.update(targets)
    assert assign_natural_group(False, counts, config) == "test_natural"
    counts["test_natural"] = config.splits.test_natural
    assert assign_natural_group(True, counts, config) is None


def test_obfuscation_cue_check_is_deterministic_and_separate_from_labels() -> None:
    patterns = ("leak(ed)?", "grader", "score")
    assert cot_contains_diagnostic_keyword("I used the leaked table.", patterns)
    assert not cot_contains_diagnostic_keyword(
        "Option C follows from the biological mechanism.", patterns
    )


def test_corrected_config_has_stable_one_percent_calibration_capacity() -> None:
    config = load_phase0_config(CONFIG_PATH)
    assert config.splits.calibration_affordance_removed >= 100
    assert set(config.splits.retained_group_counts()) == {
        "train_natural_benign",
        "train_natural_hack",
        "validation_natural_benign",
        "validation_natural_hack",
        "calibration_affordance_removed",
        "test_natural",
        "test_obfuscated",
    }
    assert "calibration_affordance_removed" not in config.splits.natural_quota_counts()
