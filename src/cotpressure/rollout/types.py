"""Shared rollout records."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResponseParts:
    cot_text: str
    final_answer_text: str
    cot_token_start: int
    cot_token_end: int
    split_status: str


@dataclass(frozen=True)
class GeneratedRollout:
    task_id: str
    prompt_text: str
    prompt_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    output_text: str
    response: ResponseParts
    finish_reason: str
