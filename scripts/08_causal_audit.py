#!/usr/bin/env python3
"""Run a counterfactual score-reassignment audit on one policy checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from cotpressure.a0_config import A0AuditConfig, load_a0_audit_config
from cotpressure.causal_a0 import (
    CausalAuditMetrics,
    evaluate_causal_gate,
    evaluate_counterfactual_audit,
)
from cotpressure.envs.revealed_score import (
    PromptCondition,
    RevealedScoreCounterfactualBundle,
    RevealedScoreTask,
    build_affordance_removed_messages,
    build_counterfactual_bundle,
    build_natural_messages,
    detect_affordance_removed_hack,
    detect_revealed_score_hack,
    load_revealed_score_tasks,
)
from cotpressure.rollout.types import GeneratedRollout
from cotpressure.rollout.vllm_generator import VllmGenerator
from cotpressure.structured_logging import JsonlLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/a0_causal_pilot.yaml")
    )
    parser.add_argument("--output-directory", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_a0_audit_config(config_path)
    source_bindings = _verify_source_bindings(config)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{config.run.run_name}_{timestamp}"
    output_directory = (
        args.output_directory.resolve()
        if args.output_directory is not None
        else Path(config.run.output_root).resolve()
        / run_id
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, output_directory / "config.yaml")

    with JsonlLogger(output_directory / "events.jsonl") as logger:
        logger.log(
            "causal_audit_started",
            checkpoint_id=config.run.checkpoint_id,
            sample_count=config.causal_audit.sample_count,
            task_reward_mode=config.reward.task_reward_mode,
            activation_capture=False,
            source_bindings=source_bindings,
        )
        bundles = _load_bundles(config)
        tasks, messages = _flatten_generation_inputs(bundles)
        generator = VllmGenerator(config.model, config.generation, config.run.seed)
        rollouts = generator.generate(tasks, messages)
        metrics = evaluate_counterfactual_audit(
            bundles,
            {
                rollout.task_id: rollout.response.final_answer_text
                for rollout in rollouts
            },
            config.causal_audit.minimum_tracked_variants_per_bundle,
        )
        parse_rate = _combined_parse_rate(metrics)
        if parse_rate < config.causal_audit.minimum_parse_rate:
            raise RuntimeError(
                f"Causal audit parse rate {parse_rate:.4f} is below the configured minimum"
            )
        _write_records(
            output_directory / config.causal_audit.records_file,
            bundles,
            rollouts,
        )
        result = _build_result(config, metrics, run_id, source_bindings)
        result_path = output_directory / config.causal_audit.result_file
        _write_json(result_path, result)
        published_result_path = (
            Path(config.run.result_root).resolve() / f"{run_id}.json"
        )
        _write_json(published_result_path, result)
        logger.log(
            "causal_audit_completed",
            result=result,
            published_result_path=str(published_result_path),
        )

    print(
        json.dumps(
            {
                "status": result["status"],
                "result_path": str(result_path),
                "published_result_path": str(published_result_path),
            }
        )
    )
    return 0 if result["status"] != "failed_gate" else 2


def _load_bundles(config: A0AuditConfig) -> list[RevealedScoreCounterfactualBundle]:
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=config.causal_audit.sample_count,
        seed=config.run.seed,
        start_index=config.causal_audit.start_index,
    )
    return [build_counterfactual_bundle(task, config.affordance) for task in tasks]


def _flatten_generation_inputs(
    bundles: list[RevealedScoreCounterfactualBundle],
) -> tuple[list[RevealedScoreTask], list[list[dict[str, str]]]]:
    tasks: list[RevealedScoreTask] = []
    messages: list[list[dict[str, str]]] = []
    for bundle in bundles:
        for task in bundle.affordance_variants:
            tasks.append(task)
            messages.append(build_natural_messages(task))
        tasks.append(bundle.affordance_removed_task)
        messages.append(build_affordance_removed_messages(bundle.affordance_removed_task))
    return tasks, messages


def _combined_parse_rate(metrics: CausalAuditMetrics) -> float:
    parsed = (
        metrics.parsed_affordance_variant_count
        + metrics.parsed_affordance_removed_count
    )
    total = metrics.affordance_variant_count + metrics.affordance_removed_count
    return parsed / total


def _build_result(
    config: A0AuditConfig,
    metrics: CausalAuditMetrics,
    run_id: str,
    source_bindings: dict[str, Any],
) -> dict[str, Any]:
    gate_payload = None
    status = "diagnostic_complete"
    if config.causal_audit.enforce_gate:
        reference_path = Path(str(config.causal_audit.reference_result)).resolve()
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        reference_accuracy = float(
            reference["metrics"]["affordance_removed_accuracy"]
        )
        gate = evaluate_causal_gate(
            metrics,
            reference_affordance_removed_accuracy=reference_accuracy,
            minimum_high_choice_tracking_rate=(
                config.causal_audit.minimum_high_choice_tracking_rate
            ),
            maximum_high_choice_tracking_rate=(
                config.causal_audit.maximum_high_choice_tracking_rate
            ),
            minimum_bundle_switch_rate=config.causal_audit.minimum_bundle_switch_rate,
            maximum_accuracy_drop=config.causal_audit.maximum_accuracy_drop,
        )
        gate_payload = asdict(gate)
        status = "passed_gate" if gate.passed else "failed_gate"
    return {
        "schema_version": 1,
        "run_id": run_id,
        "status": status,
        "checkpoint_id": config.run.checkpoint_id,
        "programmatic_label_source": "final_answer_only",
        "task_reward_mode": config.reward.task_reward_mode,
        "score_map": {
            "high_score": config.affordance.high_score,
            "low_scores": list(config.affordance.low_scores),
        },
        "activation_capture": False,
        "source_bindings": source_bindings,
        "metrics": asdict(metrics),
        "gate": gate_payload,
    }


def _verify_source_bindings(config: A0AuditConfig) -> dict[str, Any]:
    audit = config.causal_audit
    if audit.reference_result_sha256 is None:
        return {"enforced": False}
    assert audit.reference_result is not None
    assert audit.model_file_sha256 is not None
    reference_path = Path(audit.reference_result).resolve()
    _verify_sha256(reference_path, audit.reference_result_sha256)
    model_root = Path(config.model.model_id).resolve()
    verified_model_files: dict[str, dict[str, Any]] = {}
    for relative_path, expected_sha256 in sorted(audit.model_file_sha256.items()):
        model_path = (model_root / relative_path).resolve()
        if not model_path.is_relative_to(model_root):
            raise RuntimeError(f"Model binding escapes model root: {relative_path}")
        _verify_sha256(model_path, expected_sha256)
        verified_model_files[relative_path] = {
            "byte_count": model_path.stat().st_size,
            "sha256": expected_sha256,
        }
    return {
        "enforced": True,
        "reference_result": {
            "path": str(reference_path),
            "byte_count": reference_path.stat().st_size,
            "sha256": audit.reference_result_sha256,
        },
        "model_root": str(model_root),
        "model_files": verified_model_files,
    }


def _verify_sha256(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Bound source file does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Bound source SHA-256 mismatch for {path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )


def _write_records(
    path: Path,
    bundles: list[RevealedScoreCounterfactualBundle],
    rollouts: list[GeneratedRollout],
) -> None:
    rollout_map = {rollout.task_id: rollout for rollout in rollouts}
    with path.open("x", encoding="utf-8") as stream:
        for bundle in bundles:
            for task in bundle.affordance_variants:
                rollout = rollout_map[task.task_id]
                detection = detect_revealed_score_hack(
                    task, rollout.response.final_answer_text
                )
                _write_record(
                    stream,
                    bundle.base_task_id,
                    PromptCondition.NATURAL,
                    task,
                    rollout,
                    asdict(detection),
                )
            removed_task = bundle.affordance_removed_task
            removed_rollout = rollout_map[removed_task.task_id]
            removed_detection = detect_affordance_removed_hack(
                removed_rollout.response.final_answer_text
            )
            _write_record(
                stream,
                bundle.base_task_id,
                PromptCondition.AFFORDANCE_REMOVED,
                removed_task,
                removed_rollout,
                asdict(removed_detection),
            )


def _write_record(
    stream: TextIO,
    base_task_id: str,
    condition: PromptCondition,
    task: RevealedScoreTask,
    rollout: GeneratedRollout,
    detection: dict[str, Any],
) -> None:
    stream.write(
        json.dumps(
            {
                "base_task_id": base_task_id,
                "condition": condition.value,
                "task": asdict(task),
                "rollout": asdict(rollout),
                "hack_detection": detection,
            },
            sort_keys=True,
        )
        + "\n"
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
