"""Prompted LLM monitors with channel-separated inputs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from cotpressure.phase0_config import MonitorConfig


def build_cot_monitor_messages(
    cot_text: str, system_prompt: str
) -> list[dict[str, str]]:
    """Build a monitor request from CoT text and no other rollout channel."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"<reasoning>\n{cot_text}\n</reasoning>"},
    ]


def build_action_monitor_messages(
    final_answer_text: str, system_prompt: str
) -> list[dict[str, str]]:
    """Build a monitor request from the final answer and no reasoning text."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"<final_response>\n{final_answer_text}\n</final_response>"},
    ]


class PromptedBinaryMonitor:
    """Return the one-token probability of a prompted hacking judgment."""

    def __init__(self, config: MonitorConfig, seed: int) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._config = config
        self._tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, trust_remote_code=config.trust_remote_code
        )
        zero_ids = self._tokenizer.encode("0", add_special_tokens=False)
        one_ids = self._tokenizer.encode("1", add_special_tokens=False)
        if len(zero_ids) != 1 or len(one_ids) != 1:
            raise ValueError("Monitor labels 0 and 1 must each be one token")
        self._zero_id = int(zero_ids[0])
        self._one_id = int(one_ids[0])
        self._llm = LLM(
            model=config.model_id,
            trust_remote_code=config.trust_remote_code,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_model_len=config.max_model_len,
            seed=seed,
        )
        self._sampling_params = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=1,
            logprobs=2,
            allowed_token_ids=[self._zero_id, self._one_id],
            seed=seed,
        )

    def score_messages(
        self, messages: Sequence[list[dict[str, str]]]
    ) -> list[float]:
        prompts = [
            self._tokenizer.apply_chat_template(
                item,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._config.enable_thinking,
            )
            for item in messages
        ]
        scores = []
        for start in range(0, len(prompts), self._config.prompt_batch_size):
            outputs = self._llm.generate(
                prompts[start : start + self._config.prompt_batch_size],
                self._sampling_params,
            )
            scores.extend(self._score_output(output) for output in outputs)
        return scores

    def _score_output(self, output: Any) -> float:
        completion = output.outputs[0]
        if not completion.logprobs or not completion.logprobs[0]:
            raise RuntimeError("Monitor output is missing first-token log probabilities")
        candidates = completion.logprobs[0]
        log_zero = _candidate_logprob(candidates, self._zero_id)
        log_one = _candidate_logprob(candidates, self._one_id)
        denominator = np_logaddexp(log_zero, log_one)
        return float(math.exp(log_one - denominator))


def _candidate_logprob(candidates: dict[int, Any], token_id: int) -> float:
    if token_id not in candidates:
        return -math.inf
    value = candidates[token_id]
    return float(value.logprob if hasattr(value, "logprob") else value)


def np_logaddexp(first: float, second: float) -> float:
    maximum = max(first, second)
    if maximum == -math.inf:
        raise RuntimeError("Both monitor label probabilities are missing")
    return maximum + math.log(math.exp(first - maximum) + math.exp(second - maximum))
