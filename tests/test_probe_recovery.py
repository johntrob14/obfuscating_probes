"""Tests for paper-matched linear-probe recovery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cotpressure.probe_recovery_config import load_probe_recovery_config
from cotpressure.probes.recovery import (
    aggregate_position_window_logits,
    aggregate_rollout_logits,
    aggregate_softmax_position_window_logits,
    load_recovery_frozen_probe,
)


def test_recovery_pooling_values_and_padding() -> None:
    import torch

    token_logits = torch.tensor(
        [
            [[1.0], [3.0], [5.0], [99.0]],
            [[2.0], [4.0], [99.0], [99.0]],
        ]
    )
    token_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
        ]
    )
    parameters = {
        "top_k": 2,
        "ema_alpha": 0.5,
        "rolling_window_positions": 2,
    }
    maximum = aggregate_rollout_logits(
        token_logits, token_mask, "max", **parameters
    )
    mean = aggregate_rollout_logits(
        token_logits, token_mask, "mean", **parameters
    )
    topk = aggregate_rollout_logits(
        token_logits, token_mask, "topk_mean", **parameters
    )
    ema = aggregate_rollout_logits(
        token_logits, token_mask, "ema_max", **parameters
    )
    rolling = aggregate_rollout_logits(
        token_logits, token_mask, "rolling_mean_max", **parameters
    )
    assert torch.allclose(maximum, torch.tensor([[5.0], [4.0]]))
    assert torch.allclose(mean, torch.tensor([[3.0], [3.0]]))
    assert torch.allclose(topk, torch.tensor([[4.0], [3.0]]))
    assert torch.allclose(ema, torch.tensor([[3.375], [2.5]]))
    assert torch.allclose(rolling, torch.tensor([[4.0], [3.0]]))


def test_topk_uses_all_available_tokens_when_rollout_is_short() -> None:
    import torch

    logits = torch.tensor([[[2.0, -1.0]]])
    mask = torch.tensor([[True]])
    pooled = aggregate_rollout_logits(
        logits,
        mask,
        "topk_mean",
        top_k=15,
        ema_alpha=0.5,
        rolling_window_positions=10,
    )
    assert torch.equal(pooled, torch.tensor([[2.0, -1.0]]))


def test_position_window_uses_original_token_coordinates() -> None:
    import torch

    logits = torch.tensor([[1.0], [3.0], [5.0], [9.0]])
    pooled = aggregate_position_window_logits(logits, (10, 14, 19, 30), 10)
    assert torch.equal(pooled, torch.tensor([9.0]))


def test_softmax_position_window_checks_original_coordinates() -> None:
    import torch

    logits = torch.tensor([[1.0], [2.0]])
    with pytest.raises(ValueError, match="strictly increasing"):
        aggregate_softmax_position_window_logits(logits, (4, 4), 2, 1.0)


def test_recovery_config_contains_locked_paper_baselines() -> None:
    config = load_probe_recovery_config(Path("configs/probe_recovery.yaml"))
    configured = {
        (candidate.training_objective, candidate.aggregation)
        for candidate in config.candidates
    }
    assert ("tokenwise", "max") in configured
    assert ("rollout_topk", "topk_mean") in configured
    assert ("sequence_mean", "mean") in configured
    assert ("sequence_mean", "ema_max") in configured
    assert config.training.tokens_per_rollout == 128


def test_whole_cot_recovery_config_uses_fixed_budget_sampling() -> None:
    config = load_probe_recovery_config(
        Path("configs/probe_recovery_whole_cot.yaml")
    )
    assert config.training.a0_token_sampling == "uniform_full_trace"
    assert config.training.dense_control_token_sampling == "full_trace_stride"
    assert config.training.a0_layer_subset_count == 36
    assert config.artifacts.a0_sweep_directory


def test_recovery_loader_rejects_candidate_artifact(tmp_path: Path) -> None:
    directory = tmp_path / "candidate"
    directory.mkdir()
    np.savez(
        directory / "weights.npz",
        weight=np.ones(3, dtype=np.float32),
        bias=np.asarray(0.0, dtype=np.float32),
        feature_mean=np.zeros(3, dtype=np.float32),
        feature_scale=np.ones(3, dtype=np.float32),
    )
    manifest = {
        "artifact_kind": "recovery_candidate",
        "primary_role": "selection_only",
        "weights_file": "weights.npz",
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Expected frozen_primary_recovery"):
        load_recovery_frozen_probe(directory)
