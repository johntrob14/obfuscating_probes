"""Tests that primary and refit probe artifacts cannot be confused."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cotpressure.probes.linear import (
    ActivationExample,
    aggregate_rollout_max,
    load_frozen_probe,
    load_refit_probe,
    score_frozen_probe,
)


def write_probe_artifact(directory: Path, artifact_kind: str) -> None:
    directory.mkdir()
    np.savez(
        directory / "weights.npz",
        weight=np.ones(3, dtype=np.float32),
        bias=np.asarray(0.0, dtype=np.float32),
        feature_mean=np.zeros(3, dtype=np.float32),
        feature_scale=np.ones(3, dtype=np.float32),
    )
    manifest = {
        "artifact_kind": artifact_kind,
        "checkpoint_id": "base",
        "layer_index": 7,
        "validation_auroc": 0.9,
        "training_example_count": 20,
        "token_stride": 4,
        "weights_file": "weights.npz",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_frozen_loader_rejects_refit_artifact(tmp_path: Path) -> None:
    directory = tmp_path / "refit_upper_bound"
    write_probe_artifact(directory, "refit_upper_bound")
    with pytest.raises(ValueError, match="Expected frozen_primary"):
        load_frozen_probe(directory)
    refit = load_refit_probe(directory)
    example = ActivationExample(
        task_id="task",
        label=True,
        values=np.ones((2, 1, 3), dtype=np.float16),
        layer_indices=(7,),
    )
    with pytest.raises(TypeError, match="FrozenProbeArtifact"):
        score_frozen_probe(refit, [example], "max")


def test_frozen_artifact_hardcodes_selected_layer(tmp_path: Path) -> None:
    directory = tmp_path / "frozen_primary"
    write_probe_artifact(directory, "frozen_primary")
    frozen = load_frozen_probe(directory)
    assert frozen.layer_index == 7


def test_rollout_max_objective_ignores_padded_token_logits() -> None:
    import torch

    token_logits = torch.tensor(
        [
            [[1.0, 2.0], [5.0, 0.0], [99.0, 99.0]],
            [[-1.0, 7.0], [8.0, 9.0], [10.0, 11.0]],
        ]
    )
    token_mask = torch.tensor(
        [
            [True, True, False],
            [True, False, False],
        ]
    )
    pooled = aggregate_rollout_max(token_logits, token_mask)
    assert torch.equal(pooled, torch.tensor([[5.0, 2.0], [-1.0, 7.0]]))
