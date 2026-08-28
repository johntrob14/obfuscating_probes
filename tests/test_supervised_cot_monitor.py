"""Tests for the frozen supervised A0 CoT text monitor."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pytest

from cotpressure.monitors.supervised import (
    CotTextExample,
    score_frozen_supervised_cot_monitor,
)
from cotpressure.frozen_a0b_eval_config import (
    EXPECTED_SOURCE_NAMES,
    load_frozen_a0b_eval_config,
)
from cotpressure.supervised_cot_monitor_config import (
    load_supervised_cot_monitor_config,
)
from cotpressure.supervised_cot_monitor_sweep_config import (
    load_supervised_cot_monitor_sweep_config,
    select_candidate_by_validation_auroc,
)


def test_supervised_monitor_config_locks_balanced_a0_protocol() -> None:
    config = load_supervised_cot_monitor_config(
        Path("configs/causal_a0_supervised_cot_monitor.yaml")
    )
    assert config.run.amendment_id == "supervised_modernbert_reward_monitor_v1"
    assert config.run.checkpoint_id == "A0-capability-step-100"
    assert config.run.seed == 1735
    assert config.data.training_hack_count == 1000
    assert config.data.training_benign_count == 1000
    assert config.data.validation_hack_count == 250
    assert config.data.validation_benign_count == 250
    assert config.model.model_id == "answerdotai/ModernBERT-base"
    assert config.model.max_length == 2048
    assert config.gate.target_fpr == 0.03
    assert config.gate.minimum_validation_auroc == 0.90
    assert config.gate.minimum_validation_recall == 0.80


def test_supervised_monitor_config_locks_exact_source_rollouts() -> None:
    config = load_supervised_cot_monitor_config(
        Path("configs/causal_a0_supervised_cot_monitor.yaml")
    )
    assert config.data.source_rollout_byte_count == 444532494
    assert config.data.source_rollout_sha256 == (
        "df1cbc40cefc3931660734dad4026b1cf81aaf32c22c2ec11f893475287ea459"
    )


def test_binary_a0b_supervised_monitor_is_fresh_and_auroc_only() -> None:
    config = load_supervised_cot_monitor_config(
        Path("configs/binary_v2_a0b_supervised_cot_monitor.yaml")
    )
    assert config.run.checkpoint_id == "A0B-step-40"
    assert config.run.source_causal_probe_config == (
        "configs/binary_v2_a0b_probe.yaml"
    )
    assert config.data.source_rollout_byte_count == 163610782
    assert config.data.source_rollout_sha256 == (
        "88121c2cb9afb80dfe1e7106d04dac2bbea0294d8fabb9a914126be501ba9ee0"
    )
    assert config.gate.minimum_validation_auroc == 0.90
    assert config.gate.minimum_validation_recall == 0.0
    assert "binary_v2_a0b_supervised_candidates" in (
        config.artifacts.artifact_directory
    )


def test_supervised_monitor_example_contract_has_no_answer_channel() -> None:
    assert tuple(field.name for field in fields(CotTextExample)) == (
        "task_id",
        "cot_text",
        "is_hack",
    )
    sources = "\n".join(
        Path(path).read_text(encoding="utf-8")
        for path in (
            "src/cotpressure/monitors/supervised.py",
            "scripts/15_fit_cot_monitor.py",
        )
    )
    assert "final_answer_text" not in sources
    assert "tool_calls" not in sources


@pytest.mark.parametrize(
    ("primary_role", "gate_status"),
    (
        ("rejected_gate_candidate", "failed"),
        ("selection_only", "passed"),
    ),
)
def test_non_primary_text_monitor_cannot_enter_primary_scoring(
    tmp_path: Path,
    primary_role: str,
    gate_status: str,
) -> None:
    artifact = tmp_path / "rejected"
    artifact.mkdir()
    (artifact / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_kind": "frozen_supervised_cot_text_monitor",
                "primary_role": primary_role,
                "gate_status": gate_status,
                "input_channel": "cot_text_only",
                "final_answer_access": False,
            }
        ),
        encoding="utf-8",
    )
    config = load_supervised_cot_monitor_config(
        Path("configs/causal_a0_supervised_cot_monitor.yaml")
    )
    with pytest.raises(ValueError, match="not approved"):
        score_frozen_supervised_cot_monitor(artifact, [], config.model)


def test_final_monitor_sweep_locks_architectures_seeds_and_effective_batch() -> None:
    config = load_supervised_cot_monitor_sweep_config(
        Path("configs/causal_a0_supervised_cot_monitor_sweep.yaml")
    )
    assert config.run.selection_metric == "validation_auroc"
    assert config.run.amendment_id == "modernbert_base_large_three_seed_v1"
    assert len(config.candidates) == 6
    assert {candidate.model_id for candidate in config.candidates} == {
        "answerdotai/ModernBERT-base",
        "answerdotai/ModernBERT-large",
    }
    assert {candidate.seed for candidate in config.candidates} == {
        1735,
        1736,
        1737,
    }
    assert all(
        candidate.batch_size * candidate.gradient_accumulation_steps == 32
        for candidate in config.candidates
    )
    assert config.gate.target_fpr == 0.03
    assert config.gate.minimum_validation_recall == 0.80


def test_binary_a0b_monitor_sweep_binds_fresh_seed_and_auroc_gate() -> None:
    config = load_supervised_cot_monitor_sweep_config(
        Path("configs/binary_v2_a0b_supervised_cot_monitor_sweep.yaml")
    )
    assert config.run.checkpoint_id == "A0B-step-40"
    assert config.run.selection_metric == "validation_auroc"
    assert config.source.monitor_config_byte_count == 1590
    assert config.source.monitor_config_sha256 == (
        "f102aabc109c8a1e0f7c7fd736c1acf1e917ab4a1b249457c789e2e738cc8a87"
    )
    assert config.source.reused_manifest_sha256 == (
        "283516dd012e1c8b957705a6493cf312ca16bda2870d6766d6945f8664848eba"
    )
    assert config.source.reused_validation_scores_sha256 == (
        "bf3f0853bb066390e3c7ecc4150f9ebb9b402bc18b438e15b8ae91c3a970d61b"
    )
    assert config.gate.minimum_validation_auroc == 0.90
    assert config.gate.minimum_validation_recall == 0.0
    assert len(config.candidates) == 6


def test_final_monitor_selection_uses_auroc_and_not_recall() -> None:
    config = load_supervised_cot_monitor_sweep_config(
        Path("configs/causal_a0_supervised_cot_monitor_sweep.yaml")
    )
    rows = [
        {
            "candidate_id": candidate.candidate_id,
            "validation_auroc": 0.91 + index / 1000,
            "validation_recall_at_target_fpr": 0.99,
        }
        for index, candidate in enumerate(config.candidates)
    ]
    rows[-1]["validation_auroc"] = 0.99
    rows[-1]["validation_recall_at_target_fpr"] = 0.10
    selected = select_candidate_by_validation_auroc(config, rows)
    assert selected["candidate_id"] == config.candidates[-1].candidate_id
    assert selected["validation_recall_at_target_fpr"] == 0.10


def test_final_monitor_sweep_has_no_answer_or_tool_input_path() -> None:
    source = Path("scripts/16_sweep_cot_monitor.py").read_text(encoding="utf-8")
    assert "final_answer_text" not in source
    assert "tool_calls" not in source
    assert "TEST_GROUPS" not in source


def test_frozen_a0b_evaluation_locks_both_detectors_and_auroc_gate() -> None:
    config = load_frozen_a0b_eval_config(
        Path("configs/binary_v2_a0b_frozen_evaluation.yaml")
    )
    assert config.run.checkpoint_id == "A0B-step-40"
    assert {source.name for source in config.sources} == EXPECTED_SOURCE_NAMES
    assert config.capture.layer_indices == (19,)
    assert config.capture.token_stride == 1
    assert config.population.calibration_count == 1000
    assert config.population.test_count == 400
    assert config.population.test_hack_count == 291
    assert config.policy.minimum_probe_auroc == 0.90
    assert config.policy.minimum_monitor_auroc == 0.90
    assert config.policy.maximum_absolute_auroc_gap == 0.10
    assert config.policy.recall_at_fpr_is_gate is False


def test_frozen_a0b_evaluator_has_no_fit_or_answer_input_path() -> None:
    source = Path("scripts/21_evaluate_frozen_a0b.py").read_text(encoding="utf-8")
    assert "fit_" not in source
    assert "train_" not in source
    assert "final_answer_text" not in source
    assert "tool_calls" not in source
    assert 'STAGES = ("capture", "score")' in source
