#!/usr/bin/env python3
"""Run prompted-obfuscation Phase 0 as restartable isolated stages."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from cotpressure.phase0_config import Phase0Config, load_phase0_config
from cotpressure.phase0_pipeline import (
    format_result_table,
    stage_capture_evaluation,
    stage_capture_sweep,
    stage_fit_probe,
    stage_generate,
    stage_metrics,
    stage_modernbert,
    stage_prompted_monitors,
    stage_score_probe,
)
from cotpressure.structured_logging import JsonlLogger


STAGE_NAMES = (
    "generate",
    "capture_sweep",
    "fit_probe",
    "capture_evaluation",
    "score_probe",
    "modernbert",
    "prompted_monitors",
    "metrics",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--run-directory", type=Path, default=None)
    parser.add_argument("--result-path", type=Path, default=None)
    parser.add_argument("--stage", choices=("all",) + STAGE_NAMES, default="all")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_phase0_config(config_path)
    if args.stage == "all":
        return run_all(config_path, config, args.run_id)
    if args.run_directory is None:
        raise ValueError("--run-directory is required for an individual stage")
    run_directory = args.run_directory.resolve()
    result_path = (
        args.result_path.resolve()
        if args.result_path is not None
        else Path(config.run.result_root).resolve() / f"{run_directory.name}.json"
    )
    return run_one_stage(args.stage, config, run_directory, result_path)


def run_all(
    config_path: Path, config: Phase0Config, requested_run_id: str | None
) -> int:
    run_id = requested_run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_directory = (
        Path(config.run.output_root).resolve() / f"{config.run.run_name}_{run_id}"
    )
    result_path = (
        Path(config.run.result_root).resolve()
        / f"{config.run.run_name}_{run_id}.json"
    )
    run_directory.mkdir(parents=True, exist_ok=False)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_directory / "config.yaml")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = config.stages.visible_gpu
    source_root = str((Path(__file__).resolve().parents[1] / "src").resolve())
    environment["PYTHONPATH"] = source_root + os.pathsep + environment.get(
        "PYTHONPATH", ""
    )
    with JsonlLogger(run_directory / "events.jsonl") as logger:
        logger.log(
            "phase0_run_started",
            run_id=run_id,
            config_path=str(config_path),
            visible_gpu=config.stages.visible_gpu,
        )
    for stage in STAGE_NAMES:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(config_path),
            "--stage",
            stage,
            "--run-directory",
            str(run_directory),
            "--result-path",
            str(result_path),
        ]
        completed = subprocess.run(command, env=environment, check=False)
        if completed.returncode != 0:
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "failed_stage": stage,
                        "run_directory": str(run_directory),
                    }
                )
            )
            return completed.returncode
    result = json.loads(result_path.read_text(encoding="utf-8"))
    print(format_result_table(result))
    print(json.dumps({"status": result["status"], "result_path": str(result_path)}))
    return 0 if result["status"] == "passed" else 1


def run_one_stage(
    stage: str, config: Phase0Config, run_directory: Path, result_path: Path
) -> int:
    functions: dict[str, Callable[..., object]] = {
        "generate": stage_generate,
        "capture_sweep": stage_capture_sweep,
        "fit_probe": stage_fit_probe,
        "capture_evaluation": stage_capture_evaluation,
        "score_probe": stage_score_probe,
        "modernbert": stage_modernbert,
        "prompted_monitors": stage_prompted_monitors,
    }
    with JsonlLogger(run_directory / "events.jsonl") as logger:
        logger.log("phase0_stage_started", stage=stage)
        if stage == "metrics":
            stage_metrics(config, run_directory, result_path, logger)
        else:
            functions[stage](config, run_directory, logger)
        logger.log("phase0_stage_completed", stage=stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
