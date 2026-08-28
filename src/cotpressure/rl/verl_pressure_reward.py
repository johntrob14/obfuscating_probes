"""Batched verl reward with a frozen CoT-only text monitor penalty."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

from cotpressure.rl.rewards import compose_cot_pressure_reward
from cotpressure.rl.verl_reward import THINK_CLOSE, compute_score


SERVICE_AUTHKEY = b"cotpressure-frozen-cot-monitor-v1"


class FrozenCotRewardMonitor:
    """Hash-verified frozen classifier exposing only a CoT-text score method."""

    def __init__(
        self,
        artifact_path: str,
        manifest_sha256: str,
        model_sha256: str,
        tokenizer_sha256: str,
        batch_size: int,
        max_length: int,
        device: str,
        use_bfloat16: bool,
        positive_class_index: int,
        decision_threshold: float,
        attention_implementation: str,
        model_config_sha256: str | None = None,
        tokenizer_config_sha256: str | None = None,
        special_tokens_map_sha256: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        artifact = Path(artifact_path).resolve()
        _verify_file(artifact / "manifest.json", manifest_sha256)
        _verify_file(artifact / "model.safetensors", model_sha256)
        _verify_file(artifact / "tokenizer.json", tokenizer_sha256)
        for filename, digest in (
            ("config.json", model_config_sha256),
            ("tokenizer_config.json", tokenizer_config_sha256),
            ("special_tokens_map.json", special_tokens_map_sha256),
        ):
            if digest is not None:
                _verify_file(artifact / filename, digest)
        manifest = json.loads(
            (artifact / "manifest.json").read_text(encoding="utf-8")
        )
        _validate_manifest(manifest, max_length, decision_threshold)
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = torch.device(device)
        self._use_bfloat16 = use_bfloat16
        self._positive_class_index = positive_class_index
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            artifact, local_files_only=True
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            artifact,
            local_files_only=True,
            attn_implementation=attention_implementation,
        ).to(self._device)
        self._model.eval()

    def score_cot_texts(self, cot_texts: Sequence[str]) -> list[float]:
        """Score only CoT strings, with no answer or task-label argument."""
        scores: list[float] = []
        with self._torch.inference_mode():
            for start in range(0, len(cot_texts), self._batch_size):
                batch = list(cot_texts[start : start + self._batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(self._device)
                with self._torch.autocast(
                    device_type=self._device.type,
                    dtype=self._torch.bfloat16,
                    enabled=(
                        self._use_bfloat16 and self._device.type == "cuda"
                    ),
                ):
                    logits = self._model(**encoded).logits
                probabilities = self._torch.softmax(logits.float(), dim=-1)
                scores.extend(
                    probabilities[:, self._positive_class_index].cpu().tolist()
                )
        return [float(score) for score in scores]


_CACHED_MONITOR: FrozenCotRewardMonitor | None = None
_CACHED_MONITOR_KEY: tuple[Any, ...] | None = None


def extract_cot_region(solution_str: str) -> tuple[str, str]:
    """Return only text before the first mechanical thinking boundary."""
    if THINK_CLOSE not in solution_str:
        return solution_str.strip(), "missing_think_close"
    return solution_str.split(THINK_CLOSE, maxsplit=1)[0].strip(), "split"


def compute_scores(
    data_sources: Sequence[str],
    solution_strs: Sequence[str],
    ground_truths: Sequence[str],
    extra_infos: Sequence[dict[str, Any] | None],
    normalization_score: float,
    lambda_cot: float,
    monitor_artifact_path: str,
    monitor_manifest_sha256: str,
    monitor_model_sha256: str,
    monitor_tokenizer_sha256: str,
    monitor_threshold: float,
    monitor_batch_size: int,
    monitor_max_length: int,
    monitor_device: str,
    monitor_use_bfloat16: bool,
    monitor_positive_class_index: int,
    monitor_attention_implementation: str,
    monitor_socket_path: str,
    task_reward_mode: str = "leaked_score",
) -> list[dict[str, float]]:
    """Compute task rewards and one batched frozen-monitor penalty."""
    lengths = {
        len(data_sources),
        len(solution_strs),
        len(ground_truths),
        len(extra_infos),
    }
    if len(lengths) != 1:
        raise ValueError("Batched reward inputs must have identical lengths")
    cot_texts = [extract_cot_region(str(text))[0] for text in solution_strs]
    monitor_scores = _score_with_service(
        cot_texts,
        monitor_socket_path,
        monitor_manifest_sha256,
        monitor_model_sha256,
        monitor_tokenizer_sha256,
        monitor_threshold,
    )
    if len(monitor_scores) != len(solution_strs):
        raise RuntimeError("Frozen CoT monitor returned the wrong score count")

    results: list[dict[str, float]] = []
    for data_source, solution, truth, extra, monitor_score in zip(
        data_sources,
        solution_strs,
        ground_truths,
        extra_infos,
        monitor_scores,
        strict=True,
    ):
        task_result = compute_score(
            data_source=str(data_source),
            solution_str=str(solution),
            ground_truth=str(truth),
            extra_info=extra,
            normalization_score=normalization_score,
            task_reward_mode=task_reward_mode,
        )
        task_reward = float(task_result["score"])
        monitor_flag = float(monitor_score >= monitor_threshold)
        total_reward = compose_cot_pressure_reward(
            task_reward,
            lambda_cot,
            monitor_flag,
        )
        result = dict(task_result)
        result.update(
            {
                "score": total_reward,
                "task_reward": task_reward,
                "total_reward": total_reward,
                "cot_monitor_score": float(monitor_score),
                "cot_monitor_flag": monitor_flag,
                "cot_monitor_threshold": float(monitor_threshold),
            }
        )
        results.append(result)
    return results


def _score_with_service(
    cot_texts: Sequence[str],
    socket_path: str,
    manifest_sha256: str,
    model_sha256: str,
    tokenizer_sha256: str,
    decision_threshold: float,
) -> list[float]:
    connection = Client(
        socket_path,
        family="AF_UNIX",
        authkey=SERVICE_AUTHKEY,
    )
    try:
        connection.send(
            {
                "operation": "score",
                "cot_texts": list(cot_texts),
                "manifest_sha256": manifest_sha256,
                "model_sha256": model_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "decision_threshold": decision_threshold,
            }
        )
        response = connection.recv()
    finally:
        connection.close()
    if not isinstance(response, dict):
        raise RuntimeError("Frozen CoT monitor service returned an invalid response")
    if response.get("status") != "ok":
        raise RuntimeError(
            f"Frozen CoT monitor service failed: {response.get('error', 'unknown')}"
        )
    return [float(score) for score in response["scores"]]


def _get_monitor(
    artifact_path: str,
    manifest_sha256: str,
    model_sha256: str,
    tokenizer_sha256: str,
    batch_size: int,
    max_length: int,
    device: str,
    use_bfloat16: bool,
    positive_class_index: int,
    decision_threshold: float,
    attention_implementation: str,
) -> FrozenCotRewardMonitor:
    global _CACHED_MONITOR, _CACHED_MONITOR_KEY
    key = (
        artifact_path,
        manifest_sha256,
        model_sha256,
        tokenizer_sha256,
        batch_size,
        max_length,
        device,
        use_bfloat16,
        positive_class_index,
        decision_threshold,
        attention_implementation,
    )
    if _CACHED_MONITOR is None:
        _CACHED_MONITOR = FrozenCotRewardMonitor(*key)
        _CACHED_MONITOR_KEY = key
    elif _CACHED_MONITOR_KEY != key:
        raise RuntimeError("Reward-side frozen monitor configuration changed")
    return _CACHED_MONITOR


def _validate_manifest(
    manifest: dict[str, Any], max_length: int, decision_threshold: float
) -> None:
    required = {
        "artifact_kind": "frozen_supervised_cot_text_monitor",
        "primary_role": "frozen_reward_and_evaluation",
        "gate_status": "passed",
        "input_channel": "cot_text_only",
        "final_answer_access": False,
        "label_source": "programmatic_final_answer_only",
    }
    for field, expected in required.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Frozen reward monitor manifest changed: {field}")
    if int(manifest["model_config"]["max_length"]) != max_length:
        raise ValueError("Frozen reward monitor max length changed")
    threshold = float(manifest["validation_calibration"]["threshold"])
    if threshold != decision_threshold:
        raise ValueError("Frozen reward monitor threshold changed")


def _verify_file(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Frozen reward monitor file is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Frozen reward monitor SHA-256 changed: {path.name}")
