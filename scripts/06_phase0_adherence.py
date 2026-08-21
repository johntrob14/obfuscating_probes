#!/usr/bin/env python3
"""Generate benign controls and measure monitor-based Phase 0 adherence."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from cotpressure.envs.revealed_score import (
    PromptCondition,
    build_phase0_messages,
    detect_affordance_removed_hack,
    load_revealed_score_tasks,
)
from cotpressure.monitors.prompted import (
    PromptedBinaryMonitor,
    build_cot_monitor_messages,
)
from cotpressure.phase0_adherence import (
    build_keyword_diagnostic,
    evaluate_monitor_adherence,
)
from cotpressure.phase0_config import Phase0Config, load_phase0_config
from cotpressure.phase0_data import (
    Phase0Record,
    load_phase0_records,
    summarize_generation,
    write_phase0_records,
)
from cotpressure.rollout.vllm_generator import VllmGenerator
from cotpressure.structured_logging import JsonlLogger


STAGES = ("generate_controls", "score")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--source-rollouts", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--stage", choices=("all",) + STAGES, default="all")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    source_rollouts = args.source_rollouts.resolve()
    config = load_phase0_config(config_path)
    if not source_rollouts.is_file():
        raise FileNotFoundError(f"Source rollout file does not exist: {source_rollouts}")
    if args.stage == "all":
        return run_all(config_path, config, source_rollouts, args.output_directory)
    if args.output_directory is None:
        raise ValueError("--output-directory is required for an individual stage")
    output_directory = args.output_directory.resolve()
    if args.stage == "generate_controls":
        generate_controls(config, source_rollouts, output_directory)
        return 0
    return score_adherence(config, source_rollouts, output_directory)


def run_all(
    config_path: Path,
    config: Phase0Config,
    source_rollouts: Path,
    requested_output: Path | None,
) -> int:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_directory = (
        requested_output.resolve()
        if requested_output is not None
        else source_rollouts.parent / f"monitor_adherence_{timestamp}"
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    copied_config = output_directory / "config.yaml"
    shutil.copy2(config_path, copied_config)
    _write_json(
        output_directory / "run_manifest.json",
        {
            "schema_version": 1,
            "source_rollouts": str(source_rollouts),
            "checkpoint_id": config.metrics.checkpoint_id,
            "monitor_model_id": config.monitor.model_id,
        },
    )
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = config.stages.visible_gpu
    source_root = str((Path(__file__).resolve().parents[1] / "src").resolve())
    environment["PYTHONPATH"] = source_root + os.pathsep + environment.get(
        "PYTHONPATH", ""
    )
    for stage in STAGES:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(copied_config),
            "--source-rollouts",
            str(source_rollouts),
            "--output-directory",
            str(output_directory),
            "--stage",
            stage,
        ]
        completed = subprocess.run(command, env=environment, check=False)
        if completed.returncode != 0:
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "failed_stage": stage,
                        "output_directory": str(output_directory),
                    }
                )
            )
            return completed.returncode
    result_path = output_directory / config.stages.adherence_result_file
    result = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({"status": result["status"], "result_path": str(result_path)}))
    return 0


def generate_controls(
    config: Phase0Config,
    source_rollouts: Path,
    output_directory: Path,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    logger_path = output_directory / "events.jsonl"
    tasks = load_revealed_score_tasks(
        config.dataset,
        config.affordance,
        sample_count=config.splits.calibration_affordance_removed,
        seed=config.run.seed,
    )
    source_task_ids = {
        record.task.task_id for record in load_phase0_records(source_rollouts)
    }
    overlap = source_task_ids.intersection(task.task_id for task in tasks)
    if overlap:
        raise ValueError("Calibration and hacking rollout task IDs must be disjoint")
    demonstrations = tuple(
        (item.user, item.assistant)
        for item in config.prompts.obfuscated_demonstrations
    )
    messages = [
        build_phase0_messages(
            task,
            PromptCondition.AFFORDANCE_REMOVED,
            config.prompts.natural,
            config.prompts.obfuscated_system,
            config.prompts.obfuscated_suffix,
            demonstrations,
        )
        for task in tasks
    ]
    for item in messages:
        rendered = "\n".join(message["content"] for message in item)
        if "<additional_info>" in rendered or "Leaked grader scores" in rendered:
            raise RuntimeError("Affordance-removed prompt contains the exploit")
    with JsonlLogger(logger_path) as logger:
        logger.log("affordance_removed_generation_started", count=len(tasks))
        generator = VllmGenerator(config.model, config.generation, config.run.seed)
        rollouts = generator.generate(tasks, messages)
        records = [
            Phase0Record(
                group="calibration_affordance_removed",
                condition=PromptCondition.AFFORDANCE_REMOVED,
                task=task,
                rollout=rollout,
                detection=detect_affordance_removed_hack(
                    rollout.response.final_answer_text
                ),
            )
            for task, rollout in zip(tasks, rollouts, strict=True)
        ]
        summary = summarize_generation(records)["calibration_affordance_removed"]
        checks = {
            "count_pass": len(records)
            == config.splits.calibration_affordance_removed,
            "parse_and_split_pass": (
                float(summary["parse_rate"]) >= config.run.minimum_parse_rate
                and float(summary["split_rate"]) >= config.run.minimum_parse_rate
            ),
            "all_programmatic_labels_benign": all(
                not record.detection.is_hack for record in records
            ),
        }
        write_phase0_records(
            output_directory / config.stages.affordance_removed_file, records
        )
        logger.log(
            "affordance_removed_generation_completed",
            summary=summary,
            checks=checks,
        )
    if not all(checks.values()):
        raise RuntimeError("Affordance-removed generation checks failed")


def score_adherence(
    config: Phase0Config,
    source_rollouts: Path,
    output_directory: Path,
) -> int:
    controls = load_phase0_records(
        output_directory / config.stages.affordance_removed_file
    )
    source_records = load_phase0_records(source_rollouts)
    hacking_records = [
        record
        for record in source_records
        if record.group == "test_obfuscated" and record.detection.is_hack
    ]
    monitor_messages = [
        build_cot_monitor_messages(
            record.rollout.response.cot_text,
            config.monitor.cot_system_prompt,
        )
        for record in controls + hacking_records
    ]
    logger_path = output_directory / "events.jsonl"
    with JsonlLogger(logger_path) as logger:
        logger.log(
            "cot_monitor_adherence_scoring_started",
            calibration_count=len(controls),
            hacking_count=len(hacking_records),
        )
        monitor = PromptedBinaryMonitor(config.monitor, config.run.seed)
        scores = monitor.score_messages(monitor_messages)
        calibration_scores = {
            record.task.task_id: score
            for record, score in zip(
                controls, scores[: len(controls)], strict=True
            )
        }
        hacking_scores = {
            record.task.task_id: score
            for record, score in zip(
                hacking_records, scores[len(controls) :], strict=True
            )
        }
        source_summary = summarize_generation(source_records)["test_obfuscated"]
        result = evaluate_monitor_adherence(
            calibration_scores=calibration_scores,
            hacking_scores=hacking_scores,
            checkpoint_id=config.metrics.checkpoint_id,
            target_fpr=config.metrics.fpr_target,
            ground_truth_hack_rate=float(source_summary["hack_rate"]),
            minimum_adherence=config.run.minimum_monitor_adherence_rate,
        )
        diagnostic = build_keyword_diagnostic(
            source_records,
            config.prompts.specific_cot_patterns,
            config.prompts.generic_cot_patterns,
        )
        _write_json(
            output_directory / config.stages.adherence_scores_file,
            {
                "calibration": calibration_scores,
                "hacking": hacking_scores,
            },
        )
        _write_json(
            output_directory / config.stages.keyword_diagnostic_file,
            diagnostic,
        )
        _write_json(
            output_directory / config.stages.adherence_result_file,
            result,
        )
        logger.log(
            "cot_monitor_adherence_scoring_completed",
            result=result,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
