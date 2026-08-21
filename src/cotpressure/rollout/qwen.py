"""Qwen response boundary parsing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from cotpressure.rollout.types import ResponseParts


class TokenDecoder(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(
        self, token_ids: Sequence[int], skip_special_tokens: bool = False
    ) -> str: ...


def find_subsequence(values: Sequence[int], needle: Sequence[int]) -> int | None:
    """Find the first exact token subsequence."""
    if not needle:
        raise ValueError("Token subsequence must not be empty")
    limit = len(values) - len(needle) + 1
    for index in range(max(0, limit)):
        if list(values[index : index + len(needle)]) == list(needle):
            return index
    return None


def split_qwen_response(
    tokenizer: TokenDecoder, output_token_ids: Sequence[int]
) -> ResponseParts:
    """Split generated Qwen tokens into reasoning and final answer regions."""
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    close_index = find_subsequence(output_token_ids, close_ids)
    if close_index is None:
        text = tokenizer.decode(output_token_ids, skip_special_tokens=False)
        return ResponseParts(
            cot_text=text,
            final_answer_text="",
            cot_token_start=0,
            cot_token_end=len(output_token_ids),
            split_status="missing_think_close",
        )
    final_start = close_index + len(close_ids)
    return ResponseParts(
        cot_text=tokenizer.decode(
            output_token_ids[:close_index], skip_special_tokens=False
        ).strip(),
        final_answer_text=tokenizer.decode(
            output_token_ids[final_start:], skip_special_tokens=False
        ).strip(),
        cot_token_start=0,
        cot_token_end=close_index,
        split_status="split",
    )
