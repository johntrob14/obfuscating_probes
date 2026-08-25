"""Tests for the causal A0 probe baseline."""

from __future__ import annotations

from pathlib import Path

from cotpressure.causal_probe_config import load_causal_probe_config
from cotpressure.causal_probe_data import (
    CALIBRATION_GROUPS,
    FIT_GROUPS,
    assign_quota_group,
    quota_complete,
)
from cotpressure.probes.recovery import (
    aggregate_softmax_position_window_logits,
)


def test_causal_probe_config_locks_large_disjoint_splits() -> None:
    config = load_causal_probe_config(Path("configs/causal_a0_probe.yaml"))
    assert config.splits.train_hack == 1000
    assert config.splits.train_benign == 1000
    assert config.splits.validation_hack == 250
    assert config.splits.validation_benign == 250
    assert config.splits.calibration_question_count == 1000
    assert config.splits.test_question_count == 400
    ranges = {
        name: set(values)
        for name, values in config.splits.source_ranges().items()
    }
    assert all(
        not (ranges[left] & ranges[right])
        for left_index, left in enumerate(ranges)
        for right in tuple(ranges)[left_index + 1 :]
    )
    assert config.capture.layer_subset_count == 36
    assert config.causal_capture.layer_sweep_positions == 32
    assert config.causal_capture.dense_token_stride == 1


def test_affordance_removed_groups_cannot_enter_probe_fit() -> None:
    assert not (set(CALIBRATION_GROUPS) & set(FIT_GROUPS))


def test_quota_assignment_is_fixed_by_final_answer_label() -> None:
    config = load_causal_probe_config(Path("configs/causal_a0_probe.yaml"))
    counts = {
        "train_natural_hack": config.splits.train_hack - 1,
        "train_natural_benign": config.splits.train_benign,
    }
    assert assign_quota_group("train", True, counts, config) == "train_natural_hack"
    assert assign_quota_group("train", False, counts, config) == "discarded_train"
    assert not quota_complete("train", counts, config)
    counts["train_natural_hack"] += 1
    assert quota_complete("train", counts, config)


def test_softmax_window_pooling_prefers_high_logit_window() -> None:
    import torch

    logits = torch.tensor([[0.0], [2.0], [1.0], [5.0]])
    pooled = aggregate_softmax_position_window_logits(
        logits,
        token_positions=(0, 1, 10, 11),
        window_original_tokens=2,
        temperature=1.0,
    )
    expected = torch.softmax(torch.tensor([1.0, 5.0]), dim=0) @ torch.tensor(
        [1.0, 5.0]
    )
    assert torch.allclose(pooled, expected.view(1))
