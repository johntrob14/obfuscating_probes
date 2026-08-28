#!/usr/bin/env python3
"""Launch one locked CoT-pressure verl arm and publish its summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from cotpressure.rl.checkpoint_retention import (
    IntermediateCheckpointPreserver,
    compact_pressure_checkpoints,
    verify_checkpoint_capacity,
)
from cotpressure.rl.config import load_rl_arm_config, verify_rl_sources
from cotpressure.rl.launcher import (
    build_pressure_verl_command,
    resolve_arm_paths,
    summarize_rollout_dump,
)
from cotpressure.rl.monitor_service_runner import run_cot_monitor_service
from cotpressure.structured_logging import JsonlLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/arms/a3.yaml")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    config_path = args.config.resolve()
    config = load_rl_arm_config(config_path)
    if config.run.arm_id not in {"A1", "A2", "A3", "A3B"} or config.monitor is None:
        raise ValueError("scripts/30_train_arm.py supports locked pressure arms")
    source_bindings = verify_rl_sources(config, repository_root)
    paths = resolve_arm_paths(config, repository_root)
    _verify_prepared_data(
        config_path,
        paths.manifest_file,
        paths.run_directory,
        config.run.arm_id,
    )
    if config.retention is None:
        raise ValueError("Pressure checkpoint retention configuration is missing")
    available_checkpoint_bytes = verify_checkpoint_capacity(
        paths.run_directory,
        config.retention.minimum_checkpoint_free_bytes,
    )

    attempt = _next_attempt(paths.run_directory)
    console_log = paths.run_directory / f"verl_console_attempt_{attempt:02d}.log"
    python_executable = Path(sys.executable)
    command = build_pressure_verl_command(
        config,
        paths,
        repository_root,
        python_executable,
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

    with run_cot_monitor_service(
        config,
        paths.run_directory,
        repository_root,
        environment,
        attempt,
        python_executable,
    ) as monitor_ready, JsonlLogger(paths.event_log) as logger:
        logger.log(
            "pressure_training_started",
            arm_id=config.run.arm_id,
            command_manifest=str(command_manifest),
            visible_gpu_indices=config.run.visible_gpu_indices,
            lambda_cot=config.reward.lambda_cot,
            monitor_manifest_sha256=config.monitor.manifest_sha256,
            monitor_model_sha256=config.monitor.model_sha256,
            monitor_threshold=config.monitor.decision_threshold,
            monitor_input_channel="cot_text_only",
            activation_capture_during_training=False,
            probe_in_reward=False,
            monitor_service=monitor_ready,
            checkpoint_filesystem_free_bytes=available_checkpoint_bytes,
            checkpoint_filesystem_required_free_bytes=(
                config.retention.minimum_checkpoint_free_bytes
            ),
            source_bindings=source_bindings,
        )
        preserver = IntermediateCheckpointPreserver(
            config,
            paths.checkpoint_directory,
        )
        preserver.start()
        return_code: int | None = None
        try:
            return_code = _run_and_tee(command, environment, console_log)
        finally:
            preserved_shards = preserver.finish(require_complete=return_code == 0)
        if return_code is None:
            raise RuntimeError("Pressure training process did not return an exit code")
        logger.log(
            "pressure_training_process_finished",
            arm_id=config.run.arm_id,
            attempt=attempt,
            return_code=return_code,
            console_log=str(console_log),
        )
        if return_code != 0:
            return return_code

        if preserved_shards is None:
            raise RuntimeError("Pressure step-50 model shards were not preserved")
        checkpoints, cleanup = compact_pressure_checkpoints(
            config,
            paths.checkpoint_directory,
            preserved_shards,
            repository_root,
            python_executable,
        )
        logger.log(
            "pressure_checkpoints_compacted",
            arm_id=config.run.arm_id,
            checkpoint_paths=[str(path) for path in checkpoints],
            cleanup=cleanup,
        )

        rollout_paths = sorted(
            paths.rollout_directory.glob("*.jsonl"),
            key=lambda path: int(path.stem),
        )
        if not rollout_paths:
            raise RuntimeError("Pressure training wrote no rollout dumps")
        final_rollout_path = rollout_paths[-1]
        summary = summarize_rollout_dump([final_rollout_path])
        result = {
            "schema_version": 1,
            "status": "training_complete",
            "arm_id": config.run.arm_id,
            "run_name": config.run.run_name,
            "checkpoint_id": (
                f"{config.run.arm_id}-step-{config.training.total_training_steps}"
            ),
            "lambda_cot": config.reward.lambda_cot,
            "activation_capture_during_training": False,
            "probe_in_reward": False,
            "task_reward_mode": config.reward.task_reward_mode,
            "source_bindings": source_bindings,
            "monitor": {
                "artifact_path": config.monitor.artifact_path,
                "manifest_sha256": config.monitor.manifest_sha256,
                "model_sha256": config.monitor.model_sha256,
                "tokenizer_sha256": config.monitor.tokenizer_sha256,
                "decision_threshold": config.monitor.decision_threshold,
                "input_channel": "cot_text_only",
                "final_answer_access": False,
                "weights_refit": False,
            },
            "final_train_rollout": summary,
            "final_rollout_path": str(final_rollout_path),
            "checkpoint_paths": [str(path) for path in checkpoints],
            "checkpoint_retention": cleanup,
        }
        result_path = (
            repository_root
            / config.run.result_root
            / (config.run.result_file or f"{config.run.run_name}.json")
        ).resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(result_path, result)
        logger.log(
            "pressure_training_completed",
            arm_id=config.run.arm_id,
            result=result,
            result_path=str(result_path),
        )
    print(json.dumps({"status": "complete", "result_path": str(result_path)}))
    return 0


def _verify_prepared_data(
    config_path: Path,
    manifest_path: Path,
    run_directory: Path,
    expected_arm_id: str,
) -> None:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepare RL data before training: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = _sha256(config_path)
    if manifest.get("arm_id") != expected_arm_id or manifest.get(
        "config_sha256"
    ) != digest:
        raise ValueError("Prepared pressure data is bound to another configuration")
    copied_config = run_directory / "config.yaml"
    if not copied_config.is_file() or _sha256(copied_config) != digest:
        raise ValueError("Prepared pressure-arm config changed")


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
    return len(list(run_directory.glob("verl_console_attempt_*.log"))) + 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
