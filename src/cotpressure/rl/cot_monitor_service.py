"""Local GPU service for batched frozen CoT-monitor reward inference."""

from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

from cotpressure.rl.verl_pressure_reward import (
    SERVICE_AUTHKEY,
    FrozenCotRewardMonitor,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-path", type=Path, required=True)
    parser.add_argument("--ready-path", type=Path, required=True)
    parser.add_argument("--artifact-path", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--use-bfloat16", action="store_true")
    parser.add_argument("--positive-class-index", type=int, required=True)
    parser.add_argument("--decision-threshold", type=float, required=True)
    parser.add_argument("--attention-implementation", required=True)
    parser.add_argument("--model-config-sha256", default=None)
    parser.add_argument("--tokenizer-config-sha256", default=None)
    parser.add_argument("--special-tokens-map-sha256", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    socket_path = args.socket_path.resolve()
    ready_path = args.ready_path.resolve()
    if socket_path.exists() or ready_path.exists():
        raise FileExistsError("Frozen monitor service files already exist")
    monitor = FrozenCotRewardMonitor(
        args.artifact_path,
        args.manifest_sha256,
        args.model_sha256,
        args.tokenizer_sha256,
        args.batch_size,
        args.max_length,
        args.device,
        args.use_bfloat16,
        args.positive_class_index,
        args.decision_threshold,
        args.attention_implementation,
        args.model_config_sha256,
        args.tokenizer_config_sha256,
        args.special_tokens_map_sha256,
    )
    expected_lineage = {
        "manifest_sha256": args.manifest_sha256,
        "model_sha256": args.model_sha256,
        "tokenizer_sha256": args.tokenizer_sha256,
        "decision_threshold": args.decision_threshold,
    }
    listener = Listener(
        str(socket_path),
        family="AF_UNIX",
        authkey=SERVICE_AUTHKEY,
    )
    _write_json_exclusive(
        ready_path,
        {
            "schema_version": 1,
            "status": "ready",
            "socket_path": str(socket_path),
            "input_channel": "cot_text_only",
            "final_answer_access": False,
            **expected_lineage,
        },
    )
    _log("cot_monitor_service_ready", **expected_lineage)
    should_stop = False
    try:
        while not should_stop:
            connection = listener.accept()
            try:
                request = connection.recv()
                response, should_stop = _handle_request(
                    request,
                    monitor,
                    expected_lineage,
                )
                connection.send(response)
            except Exception as error:
                connection.send(
                    {"status": "error", "error": f"{type(error).__name__}: {error}"}
                )
            finally:
                connection.close()
    finally:
        listener.close()
        socket_path.unlink(missing_ok=True)
    _log("cot_monitor_service_stopped")
    return 0


def _handle_request(
    request: Any,
    monitor: FrozenCotRewardMonitor,
    expected_lineage: dict[str, str | float],
) -> tuple[dict[str, Any], bool]:
    if not isinstance(request, dict):
        raise TypeError("Monitor service request must be a mapping")
    operation = request.get("operation")
    if operation == "shutdown":
        return {"status": "ok"}, True
    if operation != "score":
        raise ValueError("Unsupported monitor service operation")
    for field, expected in expected_lineage.items():
        if request.get(field) != expected:
            raise ValueError(f"Monitor service request changed {field}")
    cot_texts = request.get("cot_texts")
    if not isinstance(cot_texts, list) or not all(
        isinstance(text, str) for text in cot_texts
    ):
        raise TypeError("Monitor service accepts only a list of CoT strings")
    scores = monitor.score_cot_texts(cot_texts)
    _log("cot_monitor_batch_scored", sample_count=len(cot_texts))
    return {"status": "ok", "scores": scores}, False


def request_service_shutdown(socket_path: Path) -> None:
    """Request a clean shutdown from a ready monitor service."""
    connection = Client(
        str(socket_path),
        family="AF_UNIX",
        authkey=SERVICE_AUTHKEY,
    )
    try:
        connection.send({"operation": "shutdown"})
        response = connection.recv()
    finally:
        connection.close()
    if response != {"status": "ok"}:
        raise RuntimeError("Frozen monitor service rejected shutdown")


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _log(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
