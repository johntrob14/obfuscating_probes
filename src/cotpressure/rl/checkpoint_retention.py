"""Bounded-disk retention and verified export for pressure checkpoints."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from cotpressure.rl.config import RLArmConfig


def verify_checkpoint_capacity(path: Path, required_free_bytes: int) -> int:
    """Require configured free space on the checkpoint filesystem."""
    available_bytes = shutil.disk_usage(path).free
    if available_bytes < required_free_bytes:
        raise RuntimeError(
            "Pressure checkpoint filesystem has "
            f"{available_bytes} free bytes, requires {required_free_bytes}"
        )
    return available_bytes


class IntermediateCheckpointPreserver:
    """Copy the first pressure evaluation checkpoint before verl rotates it."""

    def __init__(self, config: RLArmConfig, checkpoint_root: Path) -> None:
        retention = config.retention
        if retention is None:
            raise ValueError("Pressure checkpoint retention is missing")
        self._world_size = config.training.n_gpus_per_node
        self._step = retention.evaluation_checkpoint_steps[0]
        self._checkpoint_root = checkpoint_root
        self._poll_seconds = retention.copy_poll_interval_seconds
        self._temporary_directory = Path(
            tempfile.mkdtemp(
                prefix=(
                    f"cotpressure_{config.run.arm_id.lower()}_step{self._step}_"
                    "model_shards."
                ),
                dir=retention.temporary_root,
            )
        )
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=(
                f"{config.run.arm_id.lower()}-step{self._step}-"
                "checkpoint-preserver"
            ),
        )
        self._error: BaseException | None = None
        self._complete = False

    def start(self) -> None:
        self._thread.start()

    def finish(self, require_complete: bool) -> Path | None:
        self._stop_event.set()
        self._thread.join()
        if self._error is not None:
            raise RuntimeError(
                "Pressure checkpoint preservation failed"
            ) from self._error
        if require_complete and not self._complete:
            raise RuntimeError(
                f"Pressure step-{self._step} checkpoint was not preserved"
            )
        if self._complete:
            return self._temporary_directory
        self._temporary_directory.rmdir()
        return None

    def _run(self) -> None:
        marker = self._checkpoint_root / "latest_checkpointed_iteration.txt"
        try:
            while not self._stop_event.is_set():
                if marker.is_file() and marker.read_text(encoding="utf-8").strip() == str(
                    self._step
                ):
                    self._copy_model_shards()
                    self._complete = True
                    return
                self._stop_event.wait(self._poll_seconds)
        except BaseException as error:
            self._error = error

    def _copy_model_shards(self) -> None:
        actor = self._checkpoint_root / f"global_step_{self._step}" / "actor"
        shard_paths = [
            actor / f"model_world_size_{self._world_size}_rank_{rank}.pt"
            for rank in range(self._world_size)
        ]
        missing = [path for path in shard_paths if not path.is_file()]
        if missing:
            raise RuntimeError(
                f"Step-{self._step} model shards are missing: {missing}"
            )
        for path in shard_paths:
            shutil.copy2(path, self._temporary_directory / path.name)
        _write_json(
            self._temporary_directory / "preservation.json",
            {
                "schema_version": 1,
                "checkpoint_step": self._step,
                "world_size": self._world_size,
                "source_directory": str(actor),
                "model_shards": [path.name for path in shard_paths],
            },
        )


def compact_pressure_checkpoints(
    config: RLArmConfig,
    checkpoint_root: Path,
    preserved_shards: Path,
    repository_root: Path,
    python_executable: Path,
) -> tuple[list[Path], dict[str, Any]]:
    """Export both evaluation steps and remove redundant training state."""
    retention = config.retention
    if retention is None:
        raise ValueError("Pressure checkpoint retention is missing")
    terminal_step = retention.evaluation_checkpoint_steps[-1]
    terminal_actor = checkpoint_root / f"global_step_{terminal_step}" / "actor"
    removed_optimizer_bytes = _delete_ranked_files(
        terminal_actor,
        "optim_world_size_*_rank_*.pt",
        config.training.n_gpus_per_node,
    )
    terminal_output = terminal_actor / "huggingface"
    _run_recovery(
        config,
        terminal_actor,
        terminal_output,
        repository_root,
        terminal_step,
        python_executable,
    )
    removed_terminal_model_bytes = _delete_ranked_files(
        terminal_actor,
        "model_world_size_*_rank_*.pt",
        config.training.n_gpus_per_node,
    )
    _delete_ranked_files(
        terminal_actor,
        "extra_state_world_size_*_rank_*.pt",
        config.training.n_gpus_per_node,
    )

    intermediate_step = retention.evaluation_checkpoint_steps[0]
    intermediate_output = (
        checkpoint_root
        / f"global_step_{intermediate_step}"
        / "actor"
        / "huggingface"
    )
    _run_recovery(
        config,
        preserved_shards,
        intermediate_output,
        repository_root,
        intermediate_step,
        python_executable,
    )
    preserved_bytes = sum(
        path.stat().st_size
        for path in preserved_shards.glob("model_world_size_*_rank_*.pt")
    )
    shutil.rmtree(preserved_shards)
    checkpoints = _expected_checkpoint_paths(config, checkpoint_root)
    return checkpoints, {
        "format": "huggingface_evaluation_only",
        "steps": list(retention.evaluation_checkpoint_steps),
        "verl_max_live_checkpoints": config.training.max_actor_checkpoints,
        "removed_optimizer_bytes": removed_optimizer_bytes,
        "removed_terminal_fsdp_model_bytes": removed_terminal_model_bytes,
        "removed_temporary_model_bytes": preserved_bytes,
        "training_state_removed_after_verified_export": True,
    }


def _expected_checkpoint_paths(
    config: RLArmConfig, checkpoint_root: Path
) -> list[Path]:
    retention = config.retention
    if retention is None:
        raise ValueError("Pressure checkpoint retention is missing")
    paths = [
        checkpoint_root / f"global_step_{step}" / "actor" / "huggingface"
        for step in retention.evaluation_checkpoint_steps
    ]
    missing = [path for path in paths if not path.is_dir()]
    if missing:
        raise RuntimeError(f"Pressure checkpoints are missing: {missing}")
    return paths


def _run_recovery(
    config: RLArmConfig,
    checkpoint_directory: Path,
    output_directory: Path,
    repository_root: Path,
    step: int,
    python_executable: Path,
) -> None:
    retention = config.retention
    if retention is None:
        raise ValueError("Pressure checkpoint retention is missing")
    recovery_script = repository_root / retention.recovery_script
    command = [
        str(python_executable.absolute()),
        str(recovery_script),
        "--checkpoint-directory",
        str(checkpoint_directory),
        "--base-model",
        config.model.model_id,
        "--output-directory",
        str(output_directory),
        "--world-size",
        str(config.training.n_gpus_per_node),
        "--max-shard-size",
        retention.recovery_max_shard_size,
    ]
    log_path = output_directory.parent / f"recovery_step_{step}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(
            command,
            cwd=repository_root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"Pressure checkpoint recovery failed at step {step}")
    if not (output_directory / "recovery_manifest.json").is_file():
        raise RuntimeError(
            f"Pressure checkpoint recovery manifest is missing at step {step}"
        )


def _delete_ranked_files(
    directory: Path,
    pattern: str,
    expected_count: int,
) -> int:
    paths = sorted(directory.glob(pattern))
    if len(paths) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} files matching {pattern}, found {len(paths)}"
        )
    byte_count = sum(path.stat().st_size for path in paths)
    for path in paths:
        path.unlink()
    return byte_count


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
