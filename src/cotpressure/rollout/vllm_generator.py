"""vLLM-backed single-turn rollout generation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cotpressure.config import GenerationConfig, ModelConfig
from cotpressure.envs.revealed_score import RevealedScoreTask, build_natural_messages
from cotpressure.rollout.qwen import split_qwen_response
from cotpressure.rollout.types import GeneratedRollout


class VllmGenerator:
    """Generate thinking-mode Qwen rollouts with vLLM."""

    def __init__(
        self,
        model_config: ModelConfig,
        generation_config: GenerationConfig,
        seed: int,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self._model_config = model_config
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_config.model_id,
            trust_remote_code=model_config.trust_remote_code,
        )
        self._llm = LLM(
            model=model_config.model_id,
            trust_remote_code=model_config.trust_remote_code,
            tensor_parallel_size=generation_config.tensor_parallel_size,
            gpu_memory_utilization=generation_config.gpu_memory_utilization,
            max_model_len=generation_config.max_model_len,
            seed=seed,
        )
        self._sampling_params_class = SamplingParams
        self._sampling_kwargs = {
            "temperature": generation_config.temperature,
            "top_p": generation_config.top_p,
            "top_k": generation_config.top_k,
            "min_p": generation_config.min_p,
            "presence_penalty": generation_config.presence_penalty,
            "max_tokens": generation_config.max_completion_tokens,
            "seed": seed,
        }
        self._sampling_params = self._make_sampling_params(1)

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def generate(
        self,
        tasks: Sequence[RevealedScoreTask],
        messages: Sequence[list[dict[str, str]]] | None = None,
    ) -> list[GeneratedRollout]:
        if messages is None:
            prompts = [self._render_prompt(build_natural_messages(task)) for task in tasks]
        else:
            if len(messages) != len(tasks):
                raise ValueError("Prompt message count must match task count")
            prompts = [self._render_prompt(item) for item in messages]
        return self._generate_rendered(tasks, prompts, self._sampling_params)

    def generate_samples(
        self,
        tasks: Sequence[RevealedScoreTask],
        samples_per_prompt: int,
        messages: Sequence[list[dict[str, str]]] | None = None,
        sampling_seed: int | None = None,
        sample_id_prefix: str = "sample",
    ) -> list[GeneratedRollout]:
        """Generate multiple independently sampled rollouts for each prompt."""
        if samples_per_prompt <= 0:
            raise ValueError("samples_per_prompt must be positive")
        if not sample_id_prefix or ":" in sample_id_prefix:
            raise ValueError("sample_id_prefix must be non-empty and contain no colon")
        if messages is None:
            prompts = [self._render_prompt(build_natural_messages(task)) for task in tasks]
        else:
            if len(messages) != len(tasks):
                raise ValueError("Prompt message count must match task count")
            prompts = [self._render_prompt(item) for item in messages]
        return self._generate_rendered(
            tasks,
            prompts,
            self._make_sampling_params(samples_per_prompt, sampling_seed),
            sample_id_prefix,
        )

    def _generate_rendered(
        self,
        tasks: Sequence[RevealedScoreTask],
        prompts: Sequence[str],
        sampling_params: Any,
        sample_id_prefix: str = "sample",
    ) -> list[GeneratedRollout]:
        request_outputs = self._llm.generate(prompts, sampling_params)
        if len(request_outputs) != len(tasks):
            raise RuntimeError("vLLM returned a different number of outputs than prompts")
        rollouts: list[GeneratedRollout] = []
        for task, prompt, request_output in zip(
            tasks, prompts, request_outputs, strict=True
        ):
            output_count = len(request_output.outputs)
            if output_count <= 0:
                raise RuntimeError("vLLM returned no outputs for a prompt")
            for sample_index, completion in enumerate(request_output.outputs):
                output_ids = tuple(int(token_id) for token_id in completion.token_ids)
                response = split_qwen_response(self._tokenizer, output_ids)
                task_id = (
                    task.task_id
                    if output_count == 1
                    else f"{task.task_id}:{sample_id_prefix}-{sample_index:02d}"
                )
                rollouts.append(
                    GeneratedRollout(
                        task_id=task_id,
                        prompt_text=prompt,
                        prompt_token_ids=tuple(
                            int(token_id)
                            for token_id in request_output.prompt_token_ids
                        ),
                        output_token_ids=output_ids,
                        output_text=completion.text,
                        response=response,
                        finish_reason=str(completion.finish_reason),
                    )
                )
        return rollouts

    def _make_sampling_params(
        self, samples_per_prompt: int, sampling_seed: int | None = None
    ) -> Any:
        sampling_kwargs = dict(self._sampling_kwargs)
        if sampling_seed is not None:
            sampling_kwargs["seed"] = sampling_seed
        return self._sampling_params_class(
            n=samples_per_prompt,
            **sampling_kwargs,
        )

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self._model_config.enable_thinking,
        )
