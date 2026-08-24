"""Tests for response parsing, layer selection, and activation shards."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from cotpressure.rollout.activations import (
    CapturedActivation,
    evenly_spaced_layers,
    select_cot_token_positions,
)
from cotpressure.rollout.qwen import split_qwen_response
from cotpressure.rollout.storage import open_activation_shard, write_activation_shard


class CharacterTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(character) for character in text]

    def decode(
        self, token_ids: Sequence[int], skip_special_tokens: bool = False
    ) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


def test_qwen_response_split_preserves_token_boundary() -> None:
    tokenizer = CharacterTokenizer()
    output_ids = tokenizer.encode("reasoning</think><answer>B</answer>")
    parts = split_qwen_response(tokenizer, output_ids)
    assert parts.cot_text == "reasoning"
    assert parts.final_answer_text == "<answer>B</answer>"
    assert parts.cot_token_end == len("reasoning")
    assert parts.split_status == "split"


def test_default_layer_subset_matches_qwen3_design() -> None:
    assert evenly_spaced_layers(36, 8) == (0, 5, 10, 15, 20, 25, 30, 35)


def test_whole_cot_token_sampling_includes_both_endpoints() -> None:
    assert select_cot_token_positions(
        5, 15, 4, 512, "uniform_full_trace", 4
    ) == (5, 8, 11, 14)
    assert select_cot_token_positions(
        5, 8, 4, 512, "uniform_full_trace", 128
    ) == (5, 6, 7)


def test_prefix_and_dense_token_sampling_are_distinct() -> None:
    assert select_cot_token_positions(
        2, 15, 4, 8, "prefix_stride", None
    ) == (2, 6)
    assert select_cot_token_positions(
        2, 15, 4, 8, "full_trace_stride", None
    ) == (2, 6, 10, 14)


def test_fp16_shard_is_memory_mappable(tmp_path: Path) -> None:
    captures = [
        CapturedActivation(
            task_id="one",
            values=np.ones((3, 2, 5), dtype=np.float16),
            absolute_token_positions=(10, 14, 18),
            token_ids=(100, 101, 102),
        ),
        CapturedActivation(
            task_id="two",
            values=np.zeros((2, 2, 5), dtype=np.float16),
            absolute_token_positions=(20, 24),
            token_ids=(200, 201),
        ),
    ]
    summary = write_activation_shard(tmp_path, 0, captures, (0, 5), 4)
    data, metadata = open_activation_shard(summary.index_path)
    assert isinstance(data, np.memmap)
    assert data.dtype == np.float16
    assert data.shape == (5, 2, 5)
    assert metadata["token_stride"] == 4
    assert metadata["entries"][1]["offset"] == 3
    assert metadata["entries"][0]["absolute_token_positions"] == [10, 14, 18]
