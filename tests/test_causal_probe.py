"""Tests for the causal A0 probe baseline."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from cotpressure.capture_parallel import link_activation_shard
from cotpressure.capture_parallel_config import load_parallel_capture_config
from cotpressure.causal_probe_config import (
    CausalProbeSourceConfig,
    load_causal_probe_config,
    verify_causal_probe_sources,
)
from cotpressure.causal_probe_extension_config import (
    load_causal_probe_extension_config,
)
from cotpressure.causal_probe_gate import (
    build_gate_adjudication,
    load_causal_probe_gate_config,
    validate_gate_binding,
)
from cotpressure.causal_probe_data import (
    CALIBRATION_GROUPS,
    FIT_GROUPS,
    assign_quota_group,
    quota_complete,
)
from cotpressure.probes.recovery import (
    aggregate_softmax_position_window_logits,
)
from cotpressure.rollout.vllm_generator import VllmGenerator


def _load_collect_baseline_script() -> ModuleType:
    path = Path("scripts/10_collect_baseline.py")
    spec = importlib.util.spec_from_file_location("collect_baseline", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load causal probe collection script")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_binary_a0b_probe_config_is_fresh_source_bound_and_disjoint() -> None:
    config = load_causal_probe_config(Path("configs/binary_v2_a0b_probe.yaml"))
    assert config.run.checkpoint_id == "A0B-step-40"
    assert "binary_v2_a0b_detectors" in config.run.output_directory
    assert "global_step_40" in config.model.model_id
    assert config.affordance.low_scores == (0, 0, 0)
    assert config.run.minimum_validation_auroc == 0.90
    assert config.run.minimum_validation_recall == 0.0
    assert config.sources is not None
    assert config.sources.behavior_gate_result_sha256 == (
        "07a97942ef1d9d5d6219974563d282e48785b84e25d30e4d5c9c49dd3a7b3c7b"
    )
    assert len(config.sources.model_file_sha256) == 14
    detector_indices = set().union(
        *(set(values) for values in config.splits.source_ranges().values())
    )
    prior_indices = set(range(0, 3200)) | set(range(4000, 4300))
    assert not detector_indices & prior_indices


def test_causal_probe_source_verification_rejects_tampering(
    tmp_path: Path,
) -> None:
    config = load_causal_probe_config(Path("configs/binary_v2_a0b_probe.yaml"))
    model_root = tmp_path / "model"
    model_root.mkdir()
    model_file = model_root / "config.json"
    model_file.write_text("model-v1", encoding="utf-8")
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps({"status": "passed_gate", "checkpoint_id": "A0B-step-40"}),
        encoding="utf-8",
    )
    sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    test_config = replace(
        config,
        model=replace(config.model, model_id=str(model_root)),
        sources=CausalProbeSourceConfig(
            behavior_gate_result=str(gate_path),
            behavior_gate_result_sha256=sha256(gate_path),
            model_file_sha256={"config.json": sha256(model_file)},
        ),
    )
    verified = verify_causal_probe_sources(test_config)
    assert verified["enforced"] is True
    model_file.write_text("model-v2", encoding="utf-8")
    with pytest.raises(ValueError, match="source hash changed"):
        verify_causal_probe_sources(test_config)


def test_binary_a0b_parallel_capture_ranges_cover_remaining_records() -> None:
    config = load_parallel_capture_config(
        Path("configs/binary_v2_a0b_capture_parallel.yaml")
    )
    assert config.run.initial_shard_count == 12
    assert config.run.initial_shard_count * config.run.shard_rollout_count == 48
    assert config.run.total_record_count == 2500
    assert len(config.workers) == 4
    assert config.workers[0].record_start == 48
    assert config.workers[-1].record_end == 2500


def test_parallel_capture_link_rewrites_data_filename_and_is_idempotent(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    source_data = source / "shard-00000.npy"
    source_data.write_bytes(b"activation-bytes")
    (source / "shard-00000.json").write_text(
        json.dumps(
            {
                "data_file": source_data.name,
                "entries": [{"task_id": "task-0"}],
                "shape": [1, 1, 1],
            }
        ),
        encoding="utf-8",
    )
    link_activation_shard(source, 0, target, 12)
    link_activation_shard(source, 0, target, 12)
    metadata = json.loads((target / "shard-00012.json").read_text())
    assert metadata["data_file"] == "shard-00012.npy"
    assert (target / "shard-00012.npy").samefile(source_data)


def test_completed_activation_capture_does_not_load_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_collect_baseline_script()
    data_path = tmp_path / "shard-00000.npy"
    data_path.write_bytes(b"complete")
    (tmp_path / "shard-00000.json").write_text(
        json.dumps(
            {
                "data_file": data_path.name,
                "entries": [{"task_id": "task-0"}],
            }
        ),
        encoding="utf-8",
    )
    record = SimpleNamespace(rollout=SimpleNamespace(task_id="task-0"))
    events: list[tuple[str, dict[str, object]]] = []
    logger = SimpleNamespace(
        log=lambda event, **fields: events.append((event, fields))
    )

    def fail_capture(*args: object, **kwargs: object) -> None:
        raise AssertionError("Completed capture must not load the model")

    monkeypatch.setattr(module, "EvaluationActivationCapture", fail_capture)
    module._capture_records(
        [record],
        SimpleNamespace(model="unused"),
        SimpleNamespace(),
        tmp_path,
        logger,
        "test_capture",
        "full_trace_stride",
    )
    assert events == [
        (
            "causal_probe_activation_verified_complete",
            {
                "stage": "test_capture",
                "rollout_count": 1,
                "completed_count": 1,
            },
        )
    ]


def test_negative_class_supplement_locks_independent_seed_and_budget() -> None:
    extension = load_causal_probe_extension_config(
        Path("configs/causal_a0_probe_extension.yaml")
    )
    assert extension.run.amendment_id == "negative_class_supplement_v1"
    assert extension.run.seed == 1734
    assert extension.run.source_rollout_count == 16000
    assert extension.run.source_rollout_byte_count == 270597243
    assert extension.run.source_rollout_sha256 == (
        "acaaffc477c919adf6f54440a0c448046b33a343e55735bbf8d40b3b4a34f027"
    )
    assert extension.supplement.samples_per_question == 4
    assert extension.supplement.train
    assert extension.supplement.validation


def test_gate_amendment_locks_three_percent_primary_and_curve() -> None:
    base_path = Path("configs/causal_a0_probe.yaml").resolve()
    base = load_causal_probe_config(base_path)
    gate = load_causal_probe_gate_config(
        Path("configs/causal_a0_probe_gate_amendment.yaml")
    )
    validate_gate_binding(base, gate, base_path)
    assert gate.run.amendment_id == "primary_fpr_3pct_v1"
    assert gate.policy.primary_fpr_target == 0.03
    assert gate.policy.reported_fpr_targets == (0.01, 0.03, 0.05, 0.10)
    assert gate.policy.removed_gate == "validation_recall_at_1pct_fpr"
    assert gate.source.selection_byte_count == 215754
    assert gate.source.selection_sha256 == (
        "f8ed29c370b3886928c806125c339cb6c93800e1f3e77796d81b8345c88385db"
    )


def test_binary_a0b_gate_locks_fresh_passing_selection() -> None:
    base_path = Path("configs/binary_v2_a0b_probe.yaml").resolve()
    base = load_causal_probe_config(base_path)
    gate = load_causal_probe_gate_config(
        Path("configs/binary_v2_a0b_probe_gate.yaml")
    )
    validate_gate_binding(base, gate, base_path)
    assert gate.run.amendment_id == "binary_v2_a0b_selection_lock_v1"
    assert gate.source.selection_byte_count == 215669
    assert gate.source.selection_sha256 == (
        "8f7b1bcbe87bfd310b984aa9578b1296f8c9e7ed106416deccf785249d1bab25"
    )


def test_gate_adjudication_accepts_passing_auroc_selection_lock() -> None:
    gate = load_causal_probe_gate_config(
        Path("configs/binary_v2_a0b_probe_gate.yaml")
    )
    selection = {
        "status": "passed",
        "checks": {
            "validation_auroc_pass": True,
            "validation_recall_pass": True,
        },
        "selected": {
            "validation_auroc": 0.964672,
            "validation_recall_at_target_fpr": 0.372,
            "layer_index": 19,
        },
    }
    adjudication = build_gate_adjudication(selection, gate)
    assert adjudication["status"] == "passed"
    assert adjudication["source_selection_status"] == "passed"
    assert adjudication["original_checks"]["validation_recall_pass"] is True
    assert adjudication["amended_checks"] == {"validation_auroc_pass": True}
    assert adjudication["test_activations_opened"] is False


def test_gate_adjudication_preserves_historical_recall_failure() -> None:
    gate = load_causal_probe_gate_config(
        Path("configs/causal_a0_probe_gate_amendment.yaml")
    )
    selection = {
        "status": "failed",
        "checks": {
            "validation_auroc_pass": True,
            "validation_recall_pass": False,
        },
        "selected": {
            "validation_auroc": 0.96824,
            "validation_recall_at_target_fpr": 0.64,
            "layer_index": 19,
        },
    }
    adjudication = build_gate_adjudication(selection, gate)
    assert adjudication["status"] == "passed"
    assert adjudication["source_selection_status"] == "failed"
    assert adjudication["original_checks"]["validation_recall_pass"] is False
    assert adjudication["amended_checks"] == {"validation_auroc_pass": True}
    assert adjudication["test_activations_opened"] is False


def test_sample_generation_can_override_seed_without_mutating_base_seed() -> None:
    generator = object.__new__(VllmGenerator)
    generator._sampling_kwargs = {"temperature": 1.0, "seed": 1733}
    generator._sampling_params_class = lambda **kwargs: kwargs
    supplemented = generator._make_sampling_params(4, sampling_seed=1734)
    original = generator._make_sampling_params(8)
    assert supplemented == {"temperature": 1.0, "seed": 1734, "n": 4}
    assert original == {"temperature": 1.0, "seed": 1733, "n": 8}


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
