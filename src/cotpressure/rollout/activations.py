"""Evaluation-only residual stream activation capture."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cotpressure.config import CaptureConfig, ModelConfig
from cotpressure.rollout.types import GeneratedRollout


@dataclass(frozen=True)
class CapturedActivation:
    task_id: str
    values: np.ndarray
    absolute_token_positions: tuple[int, ...]
    token_ids: tuple[int, ...]


def evenly_spaced_layers(total_layers: int, subset_count: int) -> tuple[int, ...]:
    """Choose a deterministic evenly spaced layer subset including both endpoints."""
    if total_layers <= 0:
        raise ValueError("total_layers must be positive")
    if subset_count <= 0 or subset_count > total_layers:
        raise ValueError("subset_count must be in 1 to total_layers")
    if subset_count == 1:
        return (total_layers - 1,)
    indices = {
        round(index * (total_layers - 1) / (subset_count - 1))
        for index in range(subset_count)
    }
    if len(indices) != subset_count:
        raise ValueError("Layer spacing produced duplicate indices")
    return tuple(sorted(indices))


class EvaluationActivationCapture:
    """Capture selected decoder layer outputs after generation is complete."""

    def __init__(
        self,
        model_config: ModelConfig,
        capture_config: CaptureConfig,
        token_sampling: str = "prefix_stride",
        max_captured_positions: int | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel

        if not capture_config.device.startswith("cuda:"):
            raise ValueError("Activation capture device must be an explicit CUDA device")
        dtype = _torch_dtype(torch, capture_config.model_dtype)
        self._torch = torch
        self._device = torch.device(capture_config.device)
        self._token_stride = capture_config.token_stride
        self._max_cot_tokens = capture_config.max_cot_tokens
        self._token_sampling = token_sampling
        self._max_captured_positions = max_captured_positions
        if token_sampling not in {
            "prefix_stride",
            "uniform_full_trace",
            "full_trace_stride",
        }:
            raise ValueError(f"Unsupported token sampling: {token_sampling}")
        if token_sampling == "uniform_full_trace" and (
            max_captured_positions is None or max_captured_positions <= 0
        ):
            raise ValueError(
                "Uniform full-trace sampling requires a positive position budget"
            )
        self._model = AutoModel.from_pretrained(
            model_config.model_id,
            trust_remote_code=model_config.trust_remote_code,
            torch_dtype=dtype,
            attn_implementation=capture_config.attention_implementation,
        )
        self._model.eval()
        self._model.to(self._device)
        self._layers = _decoder_layers(self._model)
        if capture_config.layer_indices is None:
            self.layer_indices = evenly_spaced_layers(
                len(self._layers), capture_config.layer_subset_count
            )
        else:
            self.layer_indices = capture_config.layer_indices
        invalid_layers = [
            layer for layer in self.layer_indices if layer < 0 or layer >= len(self._layers)
        ]
        if invalid_layers:
            raise ValueError(f"Capture layer indices are invalid: {invalid_layers}")

    @property
    def total_model_layers(self) -> int:
        return len(self._layers)

    def capture(self, rollout: GeneratedRollout) -> CapturedActivation:
        """Capture one completed evaluation rollout."""
        torch = self._torch
        all_token_ids = rollout.prompt_token_ids + rollout.output_token_ids
        prompt_length = len(rollout.prompt_token_ids)
        relative_positions = select_cot_token_positions(
            rollout.response.cot_token_start,
            rollout.response.cot_token_end,
            self._token_stride,
            self._max_cot_tokens,
            self._token_sampling,
            self._max_captured_positions,
        )
        if not relative_positions:
            raise ValueError(f"Rollout {rollout.task_id} has no chain-of-thought tokens")
        absolute_positions = tuple(prompt_length + index for index in relative_positions)
        selected_token_ids = tuple(rollout.output_token_ids[index] for index in relative_positions)
        captured: dict[int, Any] = {}
        handles = []

        def make_hook(layer_index: int):
            def hook(module: Any, inputs: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                captured[layer_index] = hidden.detach()

            return hook

        for layer_index in self.layer_indices:
            handles.append(self._layers[layer_index].register_forward_hook(make_hook(layer_index)))
        try:
            input_ids = torch.tensor(
                [all_token_ids], dtype=torch.long, device=self._device
            )
            with torch.inference_mode():
                self._model(input_ids=input_ids, use_cache=False, return_dict=True)
            layer_values = []
            position_tensor = torch.tensor(
                absolute_positions, dtype=torch.long, device=self._device
            )
            for layer_index in self.layer_indices:
                values = captured[layer_index][0].index_select(0, position_tensor)
                layer_values.append(values.to(device="cpu", dtype=torch.float16))
            stacked = torch.stack(layer_values, dim=1).numpy()
        finally:
            for handle in handles:
                handle.remove()
            captured.clear()
        return CapturedActivation(
            task_id=rollout.task_id,
            values=stacked,
            absolute_token_positions=absolute_positions,
            token_ids=selected_token_ids,
        )


def select_cot_token_positions(
    cot_start: int,
    cot_end: int,
    token_stride: int,
    max_cot_tokens: int,
    token_sampling: str,
    max_captured_positions: int | None,
) -> tuple[int, ...]:
    """Select deterministic CoT positions under a configured sampling policy."""
    if cot_start < 0 or cot_end <= cot_start:
        raise ValueError("CoT token bounds must define a non-empty interval")
    if token_stride <= 0 or max_cot_tokens <= 0:
        raise ValueError("CoT token sampling limits must be positive")
    if token_sampling == "prefix_stride":
        return tuple(
            range(
                cot_start,
                min(cot_end, cot_start + max_cot_tokens),
                token_stride,
            )
        )
    if token_sampling == "full_trace_stride":
        return tuple(range(cot_start, cot_end, token_stride))
    if token_sampling != "uniform_full_trace":
        raise ValueError(f"Unsupported token sampling: {token_sampling}")
    if max_captured_positions is None or max_captured_positions <= 0:
        raise ValueError("Uniform sampling requires a positive position budget")
    token_count = cot_end - cot_start
    selected_count = min(token_count, max_captured_positions)
    offsets = np.linspace(
        0, token_count - 1, num=selected_count, dtype=np.int64
    )
    positions = tuple(cot_start + int(offset) for offset in offsets)
    if len(set(positions)) != len(positions):
        raise AssertionError("Uniform token sampling produced duplicate positions")
    return positions


def _decoder_layers(model: Any) -> Sequence[Any]:
    candidates = [
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
    ]
    for candidate in candidates:
        if candidate is not None:
            return candidate
    raise TypeError("Could not locate decoder layers on activation model")


def _torch_dtype(torch: Any, name: str) -> Any:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported model dtype: {name}")
    return mapping[name]
