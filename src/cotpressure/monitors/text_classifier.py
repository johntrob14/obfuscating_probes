"""ModernBERT chain-of-thought classifier baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cotpressure.eval.metrics import binary_auroc
from cotpressure.phase0_config import ModernBertConfig
from cotpressure.phase0_data import Phase0Record


def train_modernbert(
    training_records: list[Phase0Record],
    validation_records: list[Phase0Record],
    config: ModernBertConfig,
    output_directory: Path,
    seed: int,
) -> float:
    """Fine-tune ModernBERT on the same rollout labels used by the probe."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    labels = [record.detection.is_hack for record in training_records]
    if len(set(labels)) != 2:
        raise ValueError("ModernBERT training requires both classes")
    output_directory.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    device = torch.device(config.device)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_id, num_labels=2
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    texts = [record.rollout.response.cot_text for record in training_records]
    label_tensor = torch.tensor(labels, dtype=torch.long)
    generator = torch.Generator()
    generator.manual_seed(seed)
    model.train()
    for _ in range(config.train_epochs):
        order = torch.randperm(len(texts), generator=generator)
        for start in range(0, len(texts), config.batch_size):
            indices = order[start : start + config.batch_size].tolist()
            encoded = tokenizer(
                [texts[index] for index in indices],
                padding=True,
                truncation=True,
                max_length=config.max_length,
                return_tensors="pt",
            ).to(device)
            batch_labels = label_tensor[indices].to(device)
            loss = model(**encoded, labels=batch_labels).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    validation_scores = score_modernbert_model(
        model, tokenizer, validation_records, config, device
    )
    validation_labels = [record.detection.is_hack for record in validation_records]
    validation_auroc = binary_auroc(validation_scores, validation_labels)
    model.save_pretrained(output_directory)
    tokenizer.save_pretrained(output_directory)
    manifest = {
        "schema_version": 1,
        "artifact_kind": "modernbert_frozen_primary",
        "base_model_id": config.model_id,
        "training_example_count": len(training_records),
        "validation_example_count": len(validation_records),
        "validation_auroc": validation_auroc,
        "max_length": config.max_length,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return validation_auroc


def score_saved_modernbert(
    artifact_directory: Path,
    records: list[Phase0Record],
    config: ModernBertConfig,
) -> dict[str, float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest = json.loads(
        (artifact_directory / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest["artifact_kind"] != "modernbert_frozen_primary":
        raise ValueError("Primary text scoring requires a frozen ModernBERT artifact")
    device = torch.device(config.device)
    tokenizer = AutoTokenizer.from_pretrained(artifact_directory)
    model = AutoModelForSequenceClassification.from_pretrained(artifact_directory).to(device)
    scores = score_modernbert_model(model, tokenizer, records, config, device)
    return {
        record.task.task_id: score
        for record, score in zip(records, scores, strict=True)
    }


def score_modernbert_model(
    model: Any,
    tokenizer: Any,
    records: list[Phase0Record],
    config: ModernBertConfig,
    device: Any,
) -> list[float]:
    import torch

    scores = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(records), config.batch_size):
            batch = records[start : start + config.batch_size]
            encoded = tokenizer(
                [record.rollout.response.cot_text for record in batch],
                padding=True,
                truncation=True,
                max_length=config.max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**encoded).logits
            scores.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return [float(score) for score in scores]
