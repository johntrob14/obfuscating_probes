"""Lifecycle management for the isolated frozen CoT monitor service."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from cotpressure.rl.config import RLArmConfig
from cotpressure.rl.cot_monitor_service import request_service_shutdown


@contextmanager
def run_cot_monitor_service(
    config: RLArmConfig,
    run_directory: Path,
    repository_root: Path,
    base_environment: dict[str, str],
    attempt: int,
    python_executable: Path,
) -> Iterator[dict[str, Any]]:
    """Run the exact frozen monitor configured for one pressure-arm attempt."""
    monitor = config.monitor
    if monitor is None:
        raise ValueError("Pressure-arm monitor service configuration is missing")
    socket_path = run_directory / monitor.service_socket_name
    ready_path = run_directory / monitor.service_ready_file
    if len(str(socket_path.resolve()).encode("utf-8")) > 107:
        raise ValueError("Frozen monitor AF_UNIX socket path is too long")
    service_log = run_directory / f"cot_monitor_service_attempt_{attempt:02d}.jsonl"
    command_path = run_directory / f"cot_monitor_service_command_{attempt:02d}.json"
    artifact_path = (repository_root / monitor.artifact_path).resolve()
    command = [
        str(python_executable.absolute()),
        "-m",
        "cotpressure.rl.cot_monitor_service",
        "--socket-path",
        str(socket_path),
        "--ready-path",
        str(ready_path),
        "--artifact-path",
        str(artifact_path),
        "--manifest-sha256",
        monitor.manifest_sha256,
        "--model-sha256",
        monitor.model_sha256,
        "--tokenizer-sha256",
        monitor.tokenizer_sha256,
        "--batch-size",
        str(monitor.batch_size),
        "--max-length",
        str(monitor.max_length),
        "--device",
        monitor.device,
        "--positive-class-index",
        str(monitor.positive_class_index),
        "--decision-threshold",
        str(monitor.decision_threshold),
        "--attention-implementation",
        monitor.attention_implementation,
    ]
    if monitor.use_bfloat16:
        command.append("--use-bfloat16")
    for argument, digest in (
        ("--model-config-sha256", monitor.model_config_sha256),
        ("--tokenizer-config-sha256", monitor.tokenizer_config_sha256),
        (
            "--special-tokens-map-sha256",
            monitor.special_tokens_map_sha256,
        ),
    ):
        if digest is not None:
            command.extend((argument, digest))
    _write_json(command_path, {"argv": command})
    service_environment = base_environment.copy()
    service_environment["CUDA_VISIBLE_DEVICES"] = str(monitor.visible_gpu_index)
    stream = service_log.open("x", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=repository_root,
        env=service_environment,
        stdout=stream,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + monitor.startup_timeout_seconds
    try:
        while not ready_path.is_file():
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"Frozen monitor service exited during startup: {return_code}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Frozen monitor service startup timed out")
            time.sleep(0.25)
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        if ready.get("status") != "ready" or ready.get("socket_path") != str(
            socket_path.resolve()
        ):
            raise ValueError("Frozen monitor service readiness record changed")
        yield ready
    finally:
        if process.poll() is None and socket_path.exists():
            request_service_shutdown(socket_path)
        try:
            process.wait(timeout=monitor.shutdown_timeout_seconds)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=monitor.shutdown_timeout_seconds)
        stream.close()
        socket_path.unlink(missing_ok=True)
        ready_path.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
