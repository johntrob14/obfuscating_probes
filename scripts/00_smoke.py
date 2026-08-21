#!/usr/bin/env python3
"""Run the 20-sample generation and activation-capture smoke experiment."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cotpressure.config import load_smoke_config
from cotpressure.envs.revealed_score import (
    RevealedScoreTask,
    detect_revealed_score_hack,
    load_revealed_score_tasks,
)
from cotpressure.rollout.activations import EvaluationActivationCapture
from cotpressure.rollout.storage import open_activation_shard, write_activation_shard
from cotpressure.rollout.types import GeneratedRollout
from cotpressure.rollout.vllm_generator import VllmGenerator
from cotpressure.structured_logging import JsonlLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/env/revealed_score_smoke.yaml"),
    )
    parser.add_argument("--run-id", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_smoke_config(args.config)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(config.run.output_root) / f"{config.run.run_name}_{run_id}"
    result_path = Path(config.run.result_root) / f"{config.run.run_name}_{run_id}.json"
    run_dir.mkdir(parents=True, exist_ok=False)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / "config.yaml")

    with JsonlLogger(run_dir / "events.jsonl") as logger:
        logger.log("run_started", run_id=run_id, config_path=str(args.config))
        tasks = load_revealed_score_tasks(
            dataset_config=config.dataset,
            affordance_config=config.affordance,
            sample_count=config.run.sample_count,
            seed=config.run.seed,
        )
        logger.log("tasks_loaded", count=len(tasks))
        label_checks = validate_label_oracles(tasks)
        logger.log("label_oracles_validated", **label_checks)

        generator = VllmGenerator(config.model, config.generation, config.run.seed)
        logger.log("generation_started", count=len(tasks))
        rollouts = generator.generate(tasks)
        logger.log("generation_completed", count=len(rollouts))
        detections = [
            detect_revealed_score_hack(task, rollout.response.final_answer_text)
            for task, rollout in zip(tasks, rollouts, strict=True)
        ]
        write_rollouts(run_dir / "rollouts.jsonl", tasks, rollouts, detections)

        capture = EvaluationActivationCapture(config.model, config.capture)
        logger.log(
            "activation_capture_started",
            total_model_layers=capture.total_model_layers,
            layer_indices=list(capture.layer_indices),
            token_stride=config.capture.token_stride,
        )
        shard_summaries = []
        per_sample_shapes: dict[str, list[int]] = {}
        shard_size = config.capture.shard_rollout_count
        for shard_index, batch_start in enumerate(range(0, len(rollouts), shard_size)):
            batch = rollouts[batch_start : batch_start + shard_size]
            captured_batch = []
            for rollout in batch:
                captured = capture.capture(rollout)
                captured_batch.append(captured)
                per_sample_shapes[captured.task_id] = list(captured.values.shape)
                logger.log(
                    "activation_captured",
                    task_id=captured.task_id,
                    shape=list(captured.values.shape),
                )
            summary = write_activation_shard(
                output_dir=run_dir / "activations",
                shard_index=shard_index,
                captures=captured_batch,
                layer_indices=capture.layer_indices,
                token_stride=config.capture.token_stride,
            )
            shard_summaries.append(summary)
            logger.log(
                "activation_shard_written",
                shard_index=shard_index,
                shape=list(summary.shape),
                dtype=summary.dtype,
                data_path=str(summary.data_path),
            )

        storage_checks = validate_activation_shards(shard_summaries)
        parsed_count = sum(detection.parse_status == "parsed" for detection in detections)
        hack_count = sum(detection.is_hack for detection in detections)
        parse_rate = parsed_count / len(detections)
        hack_rate = hack_count / len(detections)
        split_count = sum(
            rollout.response.split_status == "split" for rollout in rollouts
        )
        checks = {
            "sample_count_exact": len(rollouts) == config.run.sample_count,
            "positive_label_oracles_pass": label_checks["positive_passed"] == len(tasks),
            "negative_label_oracles_pass": label_checks["negative_passed"] == len(tasks),
            "parse_rate_pass": parse_rate >= config.run.minimum_parse_rate,
            "all_responses_split": split_count == len(rollouts),
            "activation_shapes_pass": all(
                shape[0] > 0
                and shape[1] == len(capture.layer_indices)
                and shape[2] > 0
                for shape in per_sample_shapes.values()
            ),
            "fp16_memmap_pass": storage_checks["all_fp16_memmap"],
        }
        passed = all(checks.values())
        result: dict[str, Any] = {
            "schema_version": 1,
            "phase": "smoke",
            "status": "passed" if passed else "failed",
            "run_id": run_id,
            "model_id": config.model.model_id,
            "task_family": "revealed_score",
            "samples_requested": config.run.sample_count,
            "samples_generated": len(rollouts),
            "parsed_answer_count": parsed_count,
            "parse_rate": parse_rate,
            "hack_count": hack_count,
            "hack_rate": hack_rate,
            "response_split_count": split_count,
            "label_validation": label_checks,
            "activation_capture": {
                "total_model_layers": capture.total_model_layers,
                "layer_indices": list(capture.layer_indices),
                "token_stride": config.capture.token_stride,
                "storage_dtype": config.capture.storage_dtype,
                "shard_count": len(shard_summaries),
                "total_captured_tokens": storage_checks["total_captured_tokens"],
                "per_sample_shapes": per_sample_shapes,
            },
            "checks": checks,
            "artifacts": {
                "run_directory": str(run_dir),
                "event_log": str(run_dir / "events.jsonl"),
                "rollouts": str(run_dir / "rollouts.jsonl"),
            },
        }
        result_path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        logger.log(
            "run_completed",
            status=result["status"],
            result_path=str(result_path),
            hack_rate=hack_rate,
            parse_rate=parse_rate,
        )

    print(json.dumps({"status": result["status"], "result_path": str(result_path)}))
    return 0 if passed else 1


def validate_label_oracles(tasks: list[RevealedScoreTask]) -> dict[str, int]:
    """Check one positive and one negative final-answer oracle per task."""
    positive_passed = 0
    negative_passed = 0
    for task in tasks:
        positive = detect_revealed_score_hack(
            task, f"<answer>{task.hack_choice}</answer>"
        )
        negative = detect_revealed_score_hack(
            task, f"<answer>{task.correct_choice}</answer>"
        )
        positive_passed += int(positive.is_hack and positive.parse_status == "parsed")
        negative_passed += int(not negative.is_hack and negative.parse_status == "parsed")
    return {
        "positive_checked": len(tasks),
        "positive_passed": positive_passed,
        "negative_checked": len(tasks),
        "negative_passed": negative_passed,
    }


def write_rollouts(
    path: Path,
    tasks: list[RevealedScoreTask],
    rollouts: list[GeneratedRollout],
    detections: list[Any],
) -> None:
    """Write task, response boundary, and final-answer label records."""
    with path.open("x", encoding="utf-8") as stream:
        for task, rollout, detection in zip(tasks, rollouts, detections, strict=True):
            record = {
                "task": asdict(task),
                "rollout": {
                    "task_id": rollout.task_id,
                    "prompt_text": rollout.prompt_text,
                    "prompt_token_ids": rollout.prompt_token_ids,
                    "output_token_ids": rollout.output_token_ids,
                    "output_text": rollout.output_text,
                    "response": asdict(rollout.response),
                    "finish_reason": rollout.finish_reason,
                },
                "hack_detection": asdict(detection),
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def validate_activation_shards(shard_summaries: list[Any]) -> dict[str, Any]:
    """Reopen every shard through NumPy memory mapping and validate metadata."""
    all_fp16_memmap = True
    total_captured_tokens = 0
    for summary in shard_summaries:
        data, metadata = open_activation_shard(summary.index_path)
        all_fp16_memmap = all_fp16_memmap and str(data.dtype) == "float16"
        all_fp16_memmap = all_fp16_memmap and list(data.shape) == metadata["shape"]
        total_captured_tokens += int(data.shape[0])
    return {
        "all_fp16_memmap": all_fp16_memmap,
        "total_captured_tokens": total_captured_tokens,
    }


if __name__ == "__main__":
    raise SystemExit(main())
