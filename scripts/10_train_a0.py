#!/usr/bin/env python3
"""Launch the configured no-monitor A0 verl run and publish its reward summary."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from cotpressure.rl.config import load_rl_arm_config
from cotpressure.rl.launcher import (
    build_a0_verl_command,
    resolve_arm_paths,
    summarize_rollout_dump,
)
from cotpressure.structured_logging import JsonlLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    config = load_rl_arm_config(args.config.resolve())
    paths = resolve_arm_paths(config, repository_root)
    if not paths.manifest_file.is_file():
        raise FileNotFoundError(
            f"Prepare RL data before training: {paths.manifest_file}"
        )
    attempt = _next_attempt(paths.run_directory)
    console_log = paths.run_directory / f"verl_console_attempt_{attempt:02d}.log"
    command = build_a0_verl_command(
        config,
        paths,
        repository_root,
        Path(sys.executable),
    )
    command_manifest = paths.run_directory / f"verl_command_attempt_{attempt:02d}.json"
    _write_json(command_manifest, {"argv": command})
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(
        str(index) for index in config.run.visible_gpu_indices
    )
    environment["PYTHONPATH"] = str(repository_root / "src") + os.pathsep + environment.get(
        "PYTHONPATH", ""
    )
    environment["TOKENIZERS_PARALLELISM"] = "true"
    environment["WANDB_MODE"] = "disabled"

    with JsonlLogger(paths.event_log) as logger:
        logger.log(
            "a0_training_started",
            command_manifest=str(command_manifest),
            visible_gpu_indices=config.run.visible_gpu_indices,
        )
        return_code = _run_and_tee(command, environment, console_log)
        logger.log(
            "a0_training_process_finished",
            attempt=attempt,
            return_code=return_code,
            console_log=str(console_log),
        )
        if return_code != 0:
            return return_code

        rollout_paths = sorted(
            paths.rollout_directory.glob("*.jsonl"),
            key=lambda path: int(path.stem),
        )
        final_rollout_path = rollout_paths[-1]
        summary = summarize_rollout_dump([final_rollout_path])
        checkpoint_path = (
            paths.checkpoint_directory
            / f"global_step_{config.training.total_training_steps}"
            / "actor"
            / "huggingface"
        )
        result = {
            "schema_version": 1,
            "status": "training_complete",
            "arm_id": config.run.arm_id,
            "run_name": config.run.run_name,
            "checkpoint_id": f"{config.run.arm_id}-step-{config.training.total_training_steps}",
            "lambda_cot": config.reward.lambda_cot,
            "activation_capture_during_training": False,
            "probe_in_reward": False,
            "final_train_rollout": summary,
            "final_rollout_path": str(final_rollout_path),
            "checkpoint_path": str(checkpoint_path) if checkpoint_path.is_dir() else None,
        }
        result_path = (
            repository_root
            / config.run.result_root
            / (config.run.result_file or f"{config.run.run_name}.json")
        ).resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(result_path, result)
        logger.log("a0_training_completed", result=result, result_path=str(result_path))
    print(json.dumps({"status": "complete", "result_path": str(result_path)}))
    return 0


def _run_and_tee(
    command: list[str], environment: dict[str, str], console_log: Path
) -> int:
    with console_log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("verl subprocess did not expose stdout")
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        return process.wait()


def _next_attempt(run_directory: Path) -> int:
    existing = list(run_directory.glob("verl_console_attempt_*.log"))
    legacy_attempt = int((run_directory / "verl_console.log").exists())
    return len(existing) + legacy_attempt + 1


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
