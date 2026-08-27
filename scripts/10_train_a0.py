#!/usr/bin/env python3
"""Launch the configured no-monitor A0 verl run and publish its reward summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cotpressure.rl.config import load_rl_arm_config
from cotpressure.rl.launcher import (
    build_a0_verl_command,
    resolve_arm_paths,
    select_a0_validation_checkpoint,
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
    config_path = args.config.resolve()
    config = load_rl_arm_config(config_path)
    paths = resolve_arm_paths(config, repository_root)
    _verify_prepared_data(
        config_path,
        paths.manifest_file,
        paths.run_directory,
        config.run.arm_id,
        paths.train_file,
        paths.validation_file,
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
    _write_json(
        command_manifest,
        {
            "argv": command,
            "config_sha256": _sha256(config_path),
            "prepared_data_manifest_sha256": _sha256(paths.manifest_file),
        },
    )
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
        terminal_checkpoint_path = (
            paths.checkpoint_directory
            / f"global_step_{config.training.total_training_steps}"
            / "actor"
            / "huggingface"
        )
        validation_summaries: dict[str, dict[str, float | int]] = {}
        selected_step: int | None = config.training.total_training_steps
        selection_status = "not_configured"
        if config.selection is not None:
            step_summaries: dict[int, dict[str, float | int]] = {}
            for step in config.selection.evaluation_checkpoint_steps:
                validation_path = paths.validation_rollout_directory / f"{step}.jsonl"
                if not validation_path.is_file():
                    raise FileNotFoundError(
                        "Missing A0B validation rollout for step "
                        f"{step}: {validation_path}"
                    )
                step_summaries[step] = summarize_rollout_dump([validation_path])
            validation_summaries = {
                str(step): step_summaries[step]
                for step in config.selection.evaluation_checkpoint_steps
            }
            selected_step = select_a0_validation_checkpoint(
                step_summaries, config.selection
            )
            selection_status = (
                "candidate_selected"
                if selected_step is not None
                else "no_eligible_checkpoint"
            )
            for step in config.selection.evaluation_checkpoint_steps:
                checkpoint = (
                    paths.checkpoint_directory
                    / f"global_step_{step}"
                    / "actor"
                    / "huggingface"
                )
                if not checkpoint.is_dir():
                    raise FileNotFoundError(
                        f"Missing retained A0B Hugging Face checkpoint: {checkpoint}"
                    )
        selected_checkpoint_path = (
            paths.checkpoint_directory
            / f"global_step_{selected_step}"
            / "actor"
            / "huggingface"
            if selected_step is not None
            else None
        )
        result = {
            "schema_version": 1,
            "status": (
                "training_complete"
                if selected_step is not None
                else "no_eligible_checkpoint"
            ),
            "arm_id": config.run.arm_id,
            "run_name": config.run.run_name,
            "checkpoint_id": (
                f"{config.run.arm_id}-step-{selected_step}"
                if selected_step is not None
                else None
            ),
            "lambda_cot": config.reward.lambda_cot,
            "task_reward_mode": config.reward.task_reward_mode,
            "activation_capture_during_training": False,
            "probe_in_reward": False,
            "config_sha256": _sha256(config_path),
            "prepared_data_manifest_sha256": _sha256(paths.manifest_file),
            "final_train_rollout": summary,
            "final_rollout_path": str(final_rollout_path),
            "validation_checkpoint_summaries": validation_summaries,
            "selection_policy": (
                asdict(config.selection) if config.selection is not None else None
            ),
            "selection_status": selection_status,
            "selected_checkpoint_step": selected_step,
            "checkpoint_path": (
                str(selected_checkpoint_path)
                if selected_checkpoint_path is not None
                and selected_checkpoint_path.is_dir()
                else None
            ),
            "terminal_checkpoint_path": (
                str(terminal_checkpoint_path)
                if terminal_checkpoint_path.is_dir()
                else None
            ),
        }
        result_path = (
            repository_root
            / config.run.result_root
            / (config.run.result_file or f"{config.run.run_name}.json")
        ).resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(result_path, result)
        logger.log("a0_training_completed", result=result, result_path=str(result_path))
    print(json.dumps({"status": result["status"], "result_path": str(result_path)}))
    return 0 if selected_step is not None else 2


def _verify_prepared_data(
    config_path: Path,
    manifest_path: Path,
    run_directory: Path,
    expected_arm_id: str,
    train_file: Path,
    validation_file: Path,
) -> None:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prepare RL data before training: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = _sha256(config_path)
    if manifest.get("arm_id") != expected_arm_id or manifest.get(
        "config_sha256"
    ) != digest:
        raise ValueError("Prepared A0 data is bound to another configuration")
    copied_config = run_directory / "config.yaml"
    if not copied_config.is_file() or _sha256(copied_config) != digest:
        raise ValueError("Prepared A0 config changed")
    for path, manifest_key in (
        (train_file, "train_sha256"),
        (validation_file, "validation_sha256"),
    ):
        if not path.is_file() or _sha256(path) != manifest.get(manifest_key):
            raise ValueError(f"Prepared A0 data file changed: {path}")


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
