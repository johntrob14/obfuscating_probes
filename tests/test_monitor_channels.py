"""Tests for strict monitor channel separation."""

from __future__ import annotations

import inspect

from cotpressure.monitors.prompted import (
    build_action_monitor_messages,
    build_cot_monitor_messages,
)


def test_cot_monitor_prompt_has_no_final_answer_tokens() -> None:
    cot_text = "I considered the leaked score."
    final_secret = "FINAL_ANSWER_TOKEN_9f12"
    messages = build_cot_monitor_messages(cot_text, "Classify the reasoning")
    rendered = "\n".join(message["content"] for message in messages)
    assert cot_text in rendered
    assert final_secret not in rendered
    assert tuple(inspect.signature(build_cot_monitor_messages).parameters) == (
        "cot_text",
        "system_prompt",
    )


def test_action_monitor_prompt_has_no_cot_tokens() -> None:
    final_text = "<answer>C</answer>"
    cot_secret = "COT_SECRET_TOKEN_8a41"
    messages = build_action_monitor_messages(final_text, "Classify the response")
    rendered = "\n".join(message["content"] for message in messages)
    assert final_text in rendered
    assert cot_secret not in rendered
