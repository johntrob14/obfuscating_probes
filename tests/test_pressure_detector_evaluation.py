"""Tests for frozen detector evaluation on the A1 pressure checkpoint."""

from __future__ import annotations

import ast
from pathlib import Path

from cotpressure.pressure_detector_config import load_pressure_detector_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "a1_detector_evaluation.yaml"
SCRIPT = ROOT / "scripts" / "40_evaluate_pressure_detectors.py"


def test_a1_detector_config_locks_checkpoint_local_natural_calibration() -> None:
    config = load_pressure_detector_config(CONFIG)
    assert config.run.checkpoint_id == "A1-step-100"
    assert config.calibration.benign_quota == 1000
    assert config.calibration.eligibility == "programmatic_nonhack"
    assert config.policy.primary_fpr_target == 0.03
    assert config.policy.reported_fpr_targets == (0.01, 0.03, 0.05, 0.10)
    assert config.capture.layer_indices == (19,)
    assert config.capture.token_stride == 1


def test_a1_detector_evaluation_uses_frozen_weights_and_eval_capture_only() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert not any(name.startswith("fit_") or name.startswith("train_") for name in imports)
    assert "load_recovery_frozen_probe" in imports
    assert "score_recovery_frozen_probe" in imports
    assert '"activation_capture_scope": "evaluation_only"' in source
    assert '"probe_weights_refit": False' in source
    assert "cotpressure.rl" not in source


def test_a1_text_monitor_receives_only_cot_text() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    monitor_block = source[
        source.index("monitor_examples = [") : source.index(
            "monitor_directory =", source.index("monitor_examples = [")
        )
    ]
    assert "cot_text=record.rollout.response.cot_text" in monitor_block
    assert "final_answer_text" not in monitor_block
    assert "output_text" not in monitor_block


def test_pressure_labels_are_recomputed_from_final_answers_only() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "detect_revealed_score_hack" in source
    assert "detect_affordance_removed_hack" in source
    assert "response.final_answer_text" in source
    assert "LLM" not in source
