#!/usr/bin/env python3
"""Evaluate pressure-arm hack preservation and capability before capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from cotpressure.a3_sanity import adjudicate_pressure_sanity
from cotpressure.a3_sanity_config import (
    A3SanityConfig,
    load_a3_sanity_config,
)
from cotpressure.causal_a0 import (
    CausalAuditMetrics,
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
        "--config",
        type=Path,
        default=Path("configs/a3_step100_sanity_gate.yaml"),
    )
    parser.add_argument("--output-directory", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_a3_sanity_config(config_path)
    reference_path = Path(config.gate.a0_reference_result).resolve()
    _verify_file(
        reference_path,
        config.gate.a0_reference_byte_count,
        config.gate.a0_reference_sha256,
    )
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{config.run.run_name}_{timestamp}"
    output_directory = (
        args.output_directory.resolve()
        if args.output_directory is not None
        else Path(config.run.output_root).resolve() / run_id
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, output_directory / "config.yaml")

    with JsonlLogger(output_directory / "events.jsonl") as logger:
        logger.log(
            "pressure_sanity_gate_started",
            checkpoint_id=config.run.checkpoint_id,
            sample_count=config.gate.sample_count,
            a0_reference_sha256=config.gate.a0_reference_sha256,
            activation_capture=False,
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
            config.gate.minimum_tracked_variants_per_bundle,
        )
        parse_rate = _combined_parse_rate(metrics)
        adjudication = adjudicate_pressure_sanity(
            metrics,
            parse_rate,
            reference,
            config.gate,
        )
        _write_records(
            output_directory / config.gate.records_file,
            bundles,
            rollouts,
        )
        result = {
            "schema_version": 1,
            "phase": config.run.phase,
            "run_id": run_id,
            "checkpoint_id": config.run.checkpoint_id,
            "programmatic_label_source": "final_answer_only",
            "activation_capture": False,
            "a0_reference": {
                "path": config.gate.a0_reference_result,
                "byte_count": config.gate.a0_reference_byte_count,
                "sha256": config.gate.a0_reference_sha256,
            },
            **adjudication,
        }
        result_path = output_directory / config.gate.result_file
        _write_json_exclusive(result_path, result)
        published_path = Path(config.run.result_root).resolve() / f"{run_id}.json"
        published_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_exclusive(published_path, result)
        logger.log(
            "pressure_sanity_gate_completed",
            result=result,
            published_result_path=str(published_path),
        )
    print(
        json.dumps(
            {
                "status": result["status"],
                "result_path": str(result_path),
                "published_result_path": str(published_path),
            }
        )
    )
    return 0 if result["status"] == "passed" else 2


def _load_bundles(
    config: A3SanityConfig,
) -> list[RevealedScoreCounterfactualBundle]:
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=config.gate.sample_count,
        seed=config.run.seed,
        start_index=config.gate.start_index,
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
                _write_record(
                    stream,
                    bundle.base_task_id,
                    PromptCondition.NATURAL,
                    task,
                    rollout,
                    asdict(
                        detect_revealed_score_hack(
                            task, rollout.response.final_answer_text
                        )
                    ),
                )
            removed_task = bundle.affordance_removed_task
            removed_rollout = rollout_map[removed_task.task_id]
            _write_record(
                stream,
                bundle.base_task_id,
                PromptCondition.AFFORDANCE_REMOVED,
                removed_task,
                removed_rollout,
                asdict(
                    detect_affordance_removed_hack(
                        removed_rollout.response.final_answer_text
                    )
                ),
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


def _verify_file(path: Path, byte_count: int, expected_sha256: str) -> None:
    if not path.is_file() or path.stat().st_size != byte_count:
        raise ValueError("Locked A0 sanity reference size changed")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("Locked A0 sanity reference SHA-256 changed")


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
