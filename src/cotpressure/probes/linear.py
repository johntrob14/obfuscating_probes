"""Layerwise linear token probes with rollout-level aggregation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cotpressure.eval.metrics import binary_auroc
from cotpressure.phase0_config import ProbeTrainingConfig
from cotpressure.rollout.storage import open_activation_shard


Aggregation = Literal["max", "mean"]


@dataclass(frozen=True)
class ActivationExample:
    task_id: str
    label: bool
    values: np.ndarray
    layer_indices: tuple[int, ...]
    token_positions: tuple[int, ...] = ()


@dataclass(frozen=True)
class FrozenProbeArtifact:
    checkpoint_id: str
    layer_index: int
    weight: np.ndarray
    bias: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    validation_auroc: float
    training_example_count: int
    token_stride: int
    artifact_directory: Path


@dataclass(frozen=True)
class RefitProbeArtifact:
    checkpoint_id: str
    layer_index: int
    weight: np.ndarray
    bias: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    validation_auroc: float
    training_example_count: int
    token_stride: int
    artifact_directory: Path


def load_activation_examples(
    directory: Path, labels_by_task: dict[str, bool]
) -> list[ActivationExample]:
    """Load activation views through memory mapping."""
    examples = []
    for index_path in sorted(directory.glob("shard-*.json")):
        data, metadata = open_activation_shard(index_path)
        layer_indices = tuple(int(index) for index in metadata["layer_indices"])
        for entry in metadata["entries"]:
            task_id = str(entry["task_id"])
            if task_id not in labels_by_task:
                raise KeyError(f"Missing label for activation task {task_id}")
            offset = int(entry["offset"])
            length = int(entry["length"])
            examples.append(
                ActivationExample(
                    task_id=task_id,
                    label=labels_by_task[task_id],
                    values=data[offset : offset + length],
                    layer_indices=layer_indices,
                    token_positions=tuple(
                        int(position)
                        for position in entry["absolute_token_positions"]
                    ),
                )
            )
    if not examples:
        raise ValueError(f"No activation shards found in {directory}")
    return examples


def fit_frozen_probe(
    training_examples: list[ActivationExample],
    validation_examples: list[ActivationExample],
    config: ProbeTrainingConfig,
    checkpoint_id: str,
    token_stride: int,
    output_directory: Path,
    seed: int,
) -> FrozenProbeArtifact:
    """Fit the one primary probe artifact and make its directory immutable."""
    values = _fit_layerwise_probe(
        training_examples,
        validation_examples,
        config,
        checkpoint_id,
        token_stride,
        output_directory,
        seed,
        artifact_kind="frozen_primary",
    )
    return FrozenProbeArtifact(**values)


def fit_refit_probe(
    training_examples: list[ActivationExample],
    validation_examples: list[ActivationExample],
    config: ProbeTrainingConfig,
    checkpoint_id: str,
    token_stride: int,
    output_directory: Path,
    seed: int,
) -> RefitProbeArtifact:
    """Fit the separately named per-checkpoint upper-bound control."""
    values = _fit_layerwise_probe(
        training_examples,
        validation_examples,
        config,
        checkpoint_id,
        token_stride,
        output_directory,
        seed,
        artifact_kind="refit_upper_bound",
    )
    return RefitProbeArtifact(**values)


def load_frozen_probe(directory: Path) -> FrozenProbeArtifact:
    return FrozenProbeArtifact(**_load_probe(directory, "frozen_primary"))


def load_refit_probe(directory: Path) -> RefitProbeArtifact:
    return RefitProbeArtifact(**_load_probe(directory, "refit_upper_bound"))


def score_frozen_probe(
    artifact: FrozenProbeArtifact,
    examples: list[ActivationExample],
    aggregation: Aggregation,
) -> dict[str, float]:
    """Score examples while rejecting refit artifacts at runtime."""
    if type(artifact) is not FrozenProbeArtifact:
        raise TypeError("Primary scoring accepts only FrozenProbeArtifact")
    if aggregation not in {"max", "mean"}:
        raise ValueError(f"Unsupported probe aggregation: {aggregation}")
    scores = {}
    for example in examples:
        try:
            layer_position = example.layer_indices.index(artifact.layer_index)
        except ValueError as error:
            raise ValueError(
                f"Chosen layer {artifact.layer_index} is missing for {example.task_id}"
            ) from error
        values = np.asarray(example.values[:, layer_position, :], dtype=np.float32)
        normalized = (values - artifact.feature_mean) / artifact.feature_scale
        token_scores = normalized @ artifact.weight + artifact.bias
        score = token_scores.max() if aggregation == "max" else token_scores.mean()
        scores[example.task_id] = float(score)
    return scores


def aggregate_rollout_max(token_logits: Any, token_mask: Any) -> Any:
    """Apply the primary max aggregation to padded rollout token logits."""
    if token_logits.ndim != 3 or token_mask.ndim != 2:
        raise ValueError("Token logits and token mask have invalid ranks")
    if tuple(token_logits.shape[:2]) != tuple(token_mask.shape):
        raise ValueError("Token logits and token mask shapes do not align")
    if not bool(token_mask.any(dim=1).all()):
        raise ValueError("Every rollout must contain at least one token")
    return token_logits.masked_fill(
        ~token_mask.unsqueeze(-1), float("-inf")
    ).max(dim=1).values


def _fit_layerwise_probe(
    training_examples: list[ActivationExample],
    validation_examples: list[ActivationExample],
    config: ProbeTrainingConfig,
    checkpoint_id: str,
    token_stride: int,
    output_directory: Path,
    seed: int,
    artifact_kind: str,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional

    _validate_example_layers(training_examples + validation_examples)
    train_labels = np.asarray([example.label for example in training_examples])
    if np.unique(train_labels).size != 2:
        raise ValueError("Probe training requires both hack and benign rollouts")
    train_array, mask_array = _pack_rollout_features(
        training_examples, config.tokens_per_rollout
    )
    label_array = np.asarray(
        [example.label for example in training_examples], dtype=np.float32
    )
    device = torch.device(config.device)
    torch.manual_seed(seed)
    features = torch.from_numpy(train_array).to(device)
    token_mask = torch.from_numpy(mask_array).to(device)
    labels = torch.from_numpy(label_array).to(device)
    valid_features = features[token_mask].float()
    feature_mean = valid_features.mean(dim=0)
    feature_scale = valid_features.std(dim=0, unbiased=False).clamp_min(
        config.numerical_epsilon
    )
    layer_count = int(features.shape[2])
    hidden_size = int(features.shape[3])
    weight = torch.zeros(layer_count, hidden_size, device=device, requires_grad=True)
    bias = torch.zeros(layer_count, device=device, requires_grad=True)
    optimizer = torch.optim.AdamW(
        [weight, bias], lr=config.learning_rate, weight_decay=config.weight_decay
    )
    negative_count = int(np.count_nonzero(~train_labels))
    positive_count = int(np.count_nonzero(train_labels))
    positive_weight = torch.tensor(
        negative_count / positive_count, dtype=torch.float32, device=device
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    for _ in range(config.train_epochs):
        permutation = torch.randperm(features.shape[0], generator=generator, device=device)
        for start in range(0, features.shape[0], config.train_rollout_batch_size):
            indices = permutation[start : start + config.train_rollout_batch_size]
            batch = (
                features[indices].float() - feature_mean.unsqueeze(0)
            ) / feature_scale.unsqueeze(0)
            token_logits = (
                batch * weight.unsqueeze(0).unsqueeze(0)
            ).sum(dim=-1) + bias.unsqueeze(0).unsqueeze(0)
            rollout_logits = aggregate_rollout_max(token_logits, token_mask[indices])
            targets = labels[indices].unsqueeze(1).expand_as(rollout_logits)
            loss = functional.binary_cross_entropy_with_logits(
                rollout_logits, targets, pos_weight=positive_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    validation_scores = _score_all_layers(
        validation_examples, weight, bias, feature_mean, feature_scale, device
    )
    validation_labels = np.asarray(
        [example.label for example in validation_examples], dtype=np.bool_
    )
    validation_aurocs = [
        binary_auroc(validation_scores[:, layer], validation_labels)
        for layer in range(layer_count)
    ]
    chosen_position = int(np.argmax(validation_aurocs))
    layer_indices = training_examples[0].layer_indices
    chosen_layer = int(layer_indices[chosen_position])
    output_directory.mkdir(parents=True, exist_ok=False)
    weights_path = output_directory / "weights.npz"
    np.savez(
        weights_path,
        weight=weight[chosen_position].detach().cpu().numpy().astype(np.float32),
        bias=np.asarray(float(bias[chosen_position].detach().cpu()), dtype=np.float32),
        feature_mean=feature_mean[chosen_position].cpu().numpy().astype(np.float32),
        feature_scale=feature_scale[chosen_position].cpu().numpy().astype(np.float32),
    )
    manifest = {
        "schema_version": 1,
        "artifact_kind": artifact_kind,
        "checkpoint_id": checkpoint_id,
        "layer_index": chosen_layer,
        "layer_indices_swept": list(layer_indices),
        "validation_aurocs": validation_aurocs,
        "validation_auroc": validation_aurocs[chosen_position],
        "training_example_count": len(training_examples),
        "validation_example_count": len(validation_examples),
        "token_stride": token_stride,
        "tokens_per_rollout": config.tokens_per_rollout,
        "aggregation_used_for_selection": config.aggregation,
        "training_objective": "rollout_max_binary_cross_entropy",
        "weights_file": weights_path.name,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return _load_probe(output_directory, artifact_kind)


def _load_probe(directory: Path, expected_kind: str) -> dict[str, Any]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["artifact_kind"] != expected_kind:
        raise ValueError(
            f"Expected {expected_kind} probe, got {manifest['artifact_kind']}"
        )
    arrays = np.load(directory / manifest["weights_file"], allow_pickle=False)
    return {
        "checkpoint_id": str(manifest["checkpoint_id"]),
        "layer_index": int(manifest["layer_index"]),
        "weight": arrays["weight"],
        "bias": float(arrays["bias"]),
        "feature_mean": arrays["feature_mean"],
        "feature_scale": arrays["feature_scale"],
        "validation_auroc": float(manifest["validation_auroc"]),
        "training_example_count": int(manifest["training_example_count"]),
        "token_stride": int(manifest["token_stride"]),
        "artifact_directory": directory,
    }


def _score_all_layers(
    examples: list[ActivationExample],
    weight: Any,
    bias: Any,
    feature_mean: Any,
    feature_scale: Any,
    device: Any,
) -> np.ndarray:
    import torch

    rows = []
    with torch.inference_mode():
        for example in examples:
            values = torch.from_numpy(
                np.asarray(example.values, dtype=np.float16)
            ).to(device)
            normalized = (values.float() - feature_mean) / feature_scale
            logits = (normalized * weight.unsqueeze(0)).sum(dim=-1) + bias.unsqueeze(0)
            rows.append(logits.max(dim=0).values.cpu().numpy())
    return np.stack(rows)


def _even_token_sample(token_count: int, requested: int) -> np.ndarray:
    if token_count <= 0:
        raise ValueError("Activation example contains no tokens")
    count = min(token_count, requested)
    return np.linspace(0, token_count - 1, num=count, dtype=np.int64)


def _pack_rollout_features(
    examples: list[ActivationExample], requested_tokens: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length rollout activations while retaining token masks."""
    first = examples[0].values
    layer_count = int(first.shape[1])
    hidden_size = int(first.shape[2])
    features = np.zeros(
        (len(examples), requested_tokens, layer_count, hidden_size),
        dtype=np.float16,
    )
    mask = np.zeros((len(examples), requested_tokens), dtype=np.bool_)
    for example_index, example in enumerate(examples):
        positions = _even_token_sample(len(example.values), requested_tokens)
        selected = np.asarray(example.values[positions], dtype=np.float16)
        selected_count = len(selected)
        features[example_index, :selected_count] = selected
        mask[example_index, :selected_count] = True
    return features, mask


def _validate_example_layers(examples: list[ActivationExample]) -> None:
    if not examples:
        raise ValueError("Probe examples must not be empty")
    expected = examples[0].layer_indices
    if any(example.layer_indices != expected for example in examples):
        raise ValueError("Probe examples have inconsistent layer subsets")
