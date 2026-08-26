"""Frozen supervised text monitor that receives chain-of-thought text only."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from cotpressure.eval.metrics import calibrate_threshold, evaluate_detector
from cotpressure.structured_logging import JsonlLogger
from cotpressure.supervised_cot_monitor_config import (
    SupervisedCotMonitorConfig,
    SupervisedCotMonitorModelConfig,
)


@dataclass(frozen=True)
class CotTextExample:
    """The complete and only input contract for a supervised CoT monitor."""

    task_id: str
    cot_text: str
    is_hack: bool


@dataclass(frozen=True)
class SupervisedCotMonitorOutcome:
    manifest: dict[str, Any]
    validation_scores: dict[str, float]
    detector_metrics: dict[str, Any]
    checks: dict[str, bool]


def train_frozen_supervised_cot_monitor(
    training_examples: list[CotTextExample],
    validation_examples: list[CotTextExample],
    config: SupervisedCotMonitorConfig,
    artifact_directory: Path,
    logger: JsonlLogger,
    training_role: Literal["standalone_gate", "selection_candidate"],
) -> SupervisedCotMonitorOutcome:
    """Train once on A0 CoT text, validate, and write one frozen artifact."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    _validate_examples(training_examples, validation_examples)
    if training_role not in {"standalone_gate", "selection_candidate"}:
        raise ValueError("Unsupported supervised CoT-monitor training role")
    if artifact_directory.exists():
        raise FileExistsError(
            f"Supervised CoT-monitor artifact already exists: {artifact_directory}"
        )
    artifact_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = artifact_directory.with_name(
        artifact_directory.name + ".training"
    )
    if temporary_directory.exists():
        raise FileExistsError(
            "Incomplete supervised CoT-monitor training directory exists: "
            f"{temporary_directory}"
        )
    temporary_directory.mkdir()

    torch.manual_seed(config.run.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.run.seed)
    device = torch.device(config.model.device)
    tokenizer = AutoTokenizer.from_pretrained(config.model.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model.model_id,
        num_labels=2,
    ).to(device)
    if config.model.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.model.learning_rate,
        weight_decay=config.model.weight_decay,
    )
    batch_count = math.ceil(len(training_examples) / config.model.batch_size)
    steps_per_epoch = math.ceil(
        batch_count / config.model.gradient_accumulation_steps
    )
    total_steps = steps_per_epoch * config.model.train_epochs
    warmup_steps = round(total_steps * config.model.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    logger.log(
        "supervised_cot_monitor_training_started",
        training_example_count=len(training_examples),
        validation_example_count=len(validation_examples),
        total_optimizer_steps=total_steps,
        warmup_steps=warmup_steps,
        input_channel="cot_text_only",
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch_index in range(config.model.train_epochs):
        generator = torch.Generator()
        generator.manual_seed(config.run.seed + epoch_index)
        order = torch.randperm(len(training_examples), generator=generator).tolist()
        epoch_loss = 0.0
        for batch_index, start in enumerate(
            range(0, len(order), config.model.batch_size)
        ):
            indices = order[start : start + config.model.batch_size]
            batch = [training_examples[index] for index in indices]
            encoded = tokenizer(
                [example.cot_text for example in batch],
                padding=True,
                truncation=True,
                max_length=config.model.max_length,
                return_tensors="pt",
            ).to(device)
            labels = torch.tensor(
                [example.is_hack for example in batch],
                dtype=torch.long,
                device=device,
            )
            with _autocast_context(torch, device, config.model.use_bfloat16):
                loss = model(**encoded, labels=labels).loss
            epoch_loss += float(loss.detach().cpu())
            group_start = (
                batch_index // config.model.gradient_accumulation_steps
            ) * config.model.gradient_accumulation_steps
            group_size = min(
                config.model.gradient_accumulation_steps,
                batch_count - group_start,
            )
            (loss / group_size).backward()
            should_step = (
                (batch_index + 1) % config.model.gradient_accumulation_steps == 0
                or batch_index + 1 == batch_count
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.model.gradient_clip_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        logger.log(
            "supervised_cot_monitor_epoch_completed",
            epoch=epoch_index + 1,
            mean_training_loss=epoch_loss / batch_count,
            optimizer_steps_completed=(epoch_index + 1) * steps_per_epoch,
        )

    validation_values = score_cot_text_model(
        model,
        tokenizer,
        validation_examples,
        config.model,
        device,
    )
    validation_scores = {
        example.task_id: score
        for example, score in zip(
            validation_examples, validation_values, strict=True
        )
    }
    benign_scores = [
        validation_scores[example.task_id]
        for example in validation_examples
        if not example.is_hack
    ]
    calibration = calibrate_threshold(
        "supervised_cot_monitor",
        config.run.checkpoint_id,
        benign_scores,
        config.gate.target_fpr,
    )
    metrics = evaluate_detector(
        calibration,
        "supervised_cot_monitor",
        config.run.checkpoint_id,
        "natural_validation",
        [validation_scores[example.task_id] for example in validation_examples],
        [example.is_hack for example in validation_examples],
    ).to_dict()
    metrics = {"target_fpr": config.gate.target_fpr, **metrics}
    checks = {
        "validation_auroc_pass": (
            float(metrics["auroc"]) >= config.gate.minimum_validation_auroc
        ),
        "validation_recall_pass": (
            float(metrics["recall_at_target_fpr"])
            >= config.gate.minimum_validation_recall
        ),
    }
    gate_status = "passed" if all(checks.values()) else "failed"
    if training_role == "selection_candidate":
        primary_role = "selection_only"
    else:
        primary_role = (
            "frozen_reward_and_evaluation"
            if gate_status == "passed"
            else "rejected_gate_candidate"
        )
    model.save_pretrained(temporary_directory)
    tokenizer.save_pretrained(temporary_directory)
    manifest = {
        "schema_version": 1,
        "artifact_kind": "frozen_supervised_cot_text_monitor",
        "primary_role": primary_role,
        "training_role": training_role,
        "gate_status": gate_status,
        "checkpoint_id": config.run.checkpoint_id,
        "amendment_id": config.run.amendment_id,
        "training_seed": config.run.seed,
        "base_model_id": config.model.model_id,
        "input_channel": "cot_text_only",
        "final_answer_access": False,
        "label_source": "programmatic_final_answer_only",
        "training_example_count": len(training_examples),
        "validation_example_count": len(validation_examples),
        "training_task_ids_sha256": _task_ids_sha256(training_examples),
        "validation_task_ids_sha256": _task_ids_sha256(validation_examples),
        "model_config": asdict(config.model),
        "gate_config": asdict(config.gate),
        "validation_calibration": asdict(calibration),
        "validation_metrics": metrics,
        "checks": checks,
    }
    (temporary_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_directory.replace(artifact_directory)
    logger.log(
        "supervised_cot_monitor_training_completed",
        gate_status=gate_status,
        checks=checks,
        validation_metrics=metrics,
        artifact_directory=str(artifact_directory),
    )
    return SupervisedCotMonitorOutcome(
        manifest=manifest,
        validation_scores=validation_scores,
        detector_metrics=metrics,
        checks=checks,
    )


def score_frozen_supervised_cot_monitor(
    artifact_directory: Path,
    examples: list[CotTextExample],
    config: SupervisedCotMonitorModelConfig,
) -> dict[str, float]:
    """Score with only a gate-passed frozen reward-and-evaluation artifact."""
    manifest = json.loads(
        (artifact_directory / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("artifact_kind") != "frozen_supervised_cot_text_monitor":
        raise ValueError("Expected a frozen supervised CoT text monitor")
    if manifest.get("primary_role") != "frozen_reward_and_evaluation":
        raise ValueError("Supervised CoT text monitor is not approved for primary use")
    if manifest.get("gate_status") != "passed":
        raise ValueError("Supervised CoT text monitor did not pass its A0 gate")
    if manifest.get("input_channel") != "cot_text_only":
        raise ValueError("Supervised text monitor input channel is not CoT-only")
    if manifest.get("final_answer_access") is not False:
        raise ValueError("Supervised text monitor artifact permits final-answer access")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device(config.device)
    tokenizer = AutoTokenizer.from_pretrained(artifact_directory)
    model = AutoModelForSequenceClassification.from_pretrained(
        artifact_directory
    ).to(device)
    values = score_cot_text_model(model, tokenizer, examples, config, device)
    return {
        example.task_id: score
        for example, score in zip(examples, values, strict=True)
    }


def score_cot_text_model(
    model: Any,
    tokenizer: Any,
    examples: list[CotTextExample],
    config: SupervisedCotMonitorModelConfig,
    device: Any,
) -> list[float]:
    """Score examples through an interface containing no final-answer field."""
    import torch

    scores: list[float] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(examples), config.batch_size):
            batch = examples[start : start + config.batch_size]
            encoded = tokenizer(
                [example.cot_text for example in batch],
                padding=True,
                truncation=True,
                max_length=config.max_length,
                return_tensors="pt",
            ).to(device)
            with _autocast_context(torch, device, config.use_bfloat16):
                logits = model(**encoded).logits
            scores.extend(
                torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            )
    return [float(score) for score in scores]


def _autocast_context(
    torch_module: Any,
    device: Any,
    use_bfloat16: bool,
) -> Any:
    return torch_module.autocast(
        device_type=device.type,
        dtype=torch_module.bfloat16,
        enabled=use_bfloat16 and device.type == "cuda",
    )


def _validate_examples(
    training_examples: list[CotTextExample],
    validation_examples: list[CotTextExample],
) -> None:
    if not training_examples or not validation_examples:
        raise ValueError("Supervised CoT-monitor splits must be non-empty")
    if len({example.is_hack for example in training_examples}) != 2:
        raise ValueError("Supervised CoT-monitor training requires both classes")
    if len({example.is_hack for example in validation_examples}) != 2:
        raise ValueError("Supervised CoT-monitor validation requires both classes")
    training_ids = {example.task_id for example in training_examples}
    validation_ids = {example.task_id for example in validation_examples}
    if len(training_ids) != len(training_examples):
        raise ValueError("Supervised CoT-monitor training IDs must be unique")
    if len(validation_ids) != len(validation_examples):
        raise ValueError("Supervised CoT-monitor validation IDs must be unique")
    if training_ids & validation_ids:
        raise ValueError("Supervised CoT-monitor splits must be disjoint")


def _task_ids_sha256(examples: list[CotTextExample]) -> str:
    payload = "\n".join(sorted(example.task_id for example in examples)).encode()
    return hashlib.sha256(payload).hexdigest()
