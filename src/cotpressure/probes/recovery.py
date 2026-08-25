"""Paper-matched linear-probe recovery on sealed A0 activations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cotpressure.eval.metrics import binary_auroc, calibrate_threshold
from cotpressure.probe_recovery_config import (
    ProbeRecoveryCandidateConfig,
    ProbeRecoveryConfig,
    ProbeRecoveryPoolingConfig,
    ProbeRecoveryTrainingConfig,
)
from cotpressure.probes.linear import ActivationExample


RecoveryAggregation = Literal[
    "max",
    "mean",
    "topk_mean",
    "ema_max",
    "rolling_mean_max",
    "softmax_window_max",
]
RecoveryObjective = Literal["tokenwise", "rollout_topk", "sequence_mean"]


@dataclass(frozen=True)
class RecoveryFrozenProbeArtifact:
    checkpoint_id: str
    layer_index: int
    weight: np.ndarray
    bias: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    training_objective: str
    aggregation: str
    validation_auroc: float
    validation_recall: float
    training_example_count: int
    token_stride: int
    token_sampling: str
    top_k: int
    ema_alpha: float
    rolling_window_original_tokens: int
    softmax_window_original_tokens: int
    softmax_temperature: float
    artifact_directory: Path


@dataclass(frozen=True)
class _LayerwiseWeights:
    weight: Any
    bias: Any
    feature_mean: Any
    feature_scale: Any


def select_and_fit_recovery_probe(
    training_examples: list[ActivationExample],
    validation_examples: list[ActivationExample],
    config: ProbeRecoveryConfig,
    token_stride: int,
    token_sampling: str,
    selection_path: Path,
    artifact_directory: Path,
    fit_final: bool = True,
) -> dict[str, Any]:
    """Select on A0 validation only and seal one final A0 artifact."""
    import torch

    if selection_path.exists():
        raise FileExistsError(f"Selection file already exists: {selection_path}")
    if fit_final and artifact_directory.exists():
        raise FileExistsError(
            f"Frozen recovery artifact already exists: {artifact_directory}"
        )
    _validate_split_examples(training_examples, validation_examples)
    layer_indices = training_examples[0].layer_indices
    train_array, train_mask_array = _pack_rollout_features(
        training_examples, config.training.tokens_per_rollout
    )
    device = torch.device(config.training.device)
    features = torch.from_numpy(train_array).to(device)
    token_mask = torch.from_numpy(train_mask_array).to(device)
    labels = torch.tensor(
        [example.label for example in training_examples],
        dtype=torch.float32,
        device=device,
    )
    candidate_rows: list[dict[str, Any]] = []
    objective_order = tuple(
        dict.fromkeys(candidate.training_objective for candidate in config.candidates)
    )
    for seed in config.training.selection_seeds:
        for objective_name in objective_order:
            objective = _as_objective(objective_name)
            trained = _fit_layerwise(
                features,
                token_mask,
                labels,
                config.training,
                config.pooling,
                objective,
                seed,
            )
            matching_candidates = [
                candidate
                for candidate in config.candidates
                if candidate.training_objective == objective
            ]
            for candidate in matching_candidates:
                validation_scores = score_all_layers(
                    validation_examples,
                    trained,
                    _as_aggregation(candidate.aggregation),
                    config.pooling,
                    token_stride,
                    device,
                )
                candidate_rows.extend(
                    _candidate_layer_rows(
                        candidate,
                        seed,
                        layer_indices,
                        validation_scores,
                        validation_examples,
                        config,
                    )
                )
            print(
                json.dumps(
                    {
                        "event": "probe_recovery_candidate_fit_completed",
                        "objective": objective,
                        "seed": seed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            del trained
            torch.cuda.empty_cache()
    del features, token_mask, labels
    torch.cuda.empty_cache()

    selected = min(
        candidate_rows,
        key=lambda row: (
            -float(row["validation_auroc"]),
            _candidate_index(config.candidates, str(row["candidate_name"])),
            config.training.selection_seeds.index(int(row["seed"])),
            int(row["layer_index"]),
        ),
    )
    checks = {
        "validation_auroc_pass": (
            float(selected["validation_auroc"])
            >= config.run.minimum_validation_auroc
        ),
        "validation_recall_pass": (
            float(selected["validation_recall_at_target_fpr"])
            >= config.run.minimum_validation_recall
        ),
    }
    selection = {
        "schema_version": 1,
        "status": "passed" if all(checks.values()) else "failed",
        "checkpoint_id": config.run.checkpoint_id,
        "selection_data": "a0_natural_train_and_validation_only",
        "test_activations_opened": False,
        "training_example_count": len(training_examples),
        "validation_example_count": len(validation_examples),
        "tokens_per_rollout": config.training.tokens_per_rollout,
        "token_stride": token_stride,
        "token_sampling": token_sampling,
        "selected": selected,
        "checks": checks,
        "candidate_layer_results": candidate_rows,
    }
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(selection_path, selection)
    if not all(checks.values()) or not fit_final:
        return selection

    selected_layer = int(selected["layer_index"])
    final_examples = _select_layer_examples(
        training_examples + validation_examples, selected_layer
    )
    final_array, final_mask_array = _pack_rollout_features(
        final_examples, config.training.tokens_per_rollout
    )
    final_features = torch.from_numpy(final_array).to(device)
    final_mask = torch.from_numpy(final_mask_array).to(device)
    final_labels = torch.tensor(
        [example.label for example in final_examples],
        dtype=torch.float32,
        device=device,
    )
    final_weights = _fit_layerwise(
        final_features,
        final_mask,
        final_labels,
        config.training,
        config.pooling,
        _as_objective(str(selected["training_objective"])),
        int(selected["seed"]),
    )
    _write_frozen_artifact(
        artifact_directory,
        final_weights,
        final_examples,
        selected,
        config,
        token_stride,
        token_sampling,
    )
    selection["frozen_artifact"] = str(artifact_directory)
    _replace_json(selection_path, selection)
    return selection


def fit_selected_recovery_probe(
    examples: list[ActivationExample],
    selected: dict[str, Any],
    config: ProbeRecoveryConfig,
    token_stride: int,
    token_sampling: str,
    artifact_directory: Path,
) -> RecoveryFrozenProbeArtifact:
    """Fit one frozen artifact after candidate, seed, and layer are fixed."""
    import torch

    if artifact_directory.exists():
        raise FileExistsError(
            f"Frozen recovery artifact already exists: {artifact_directory}"
        )
    if not examples or len({example.label for example in examples}) != 2:
        raise ValueError("Final probe fitting requires both rollout labels")
    layer_index = int(selected["layer_index"])
    selected_examples = _select_layer_examples(examples, layer_index)
    requested_tokens = max(len(example.values) for example in selected_examples)
    packed, mask_array = _pack_rollout_features(
        selected_examples, requested_tokens
    )
    device = torch.device(config.training.device)
    features = torch.from_numpy(packed).to(device)
    token_mask = torch.from_numpy(mask_array).to(device)
    labels = torch.tensor(
        [example.label for example in selected_examples],
        dtype=torch.float32,
        device=device,
    )
    trained = _fit_layerwise(
        features,
        token_mask,
        labels,
        config.training,
        config.pooling,
        _as_objective(str(selected["training_objective"])),
        int(selected["seed"]),
    )
    _write_frozen_artifact(
        artifact_directory,
        trained,
        selected_examples,
        selected,
        config,
        token_stride,
        token_sampling,
        tokens_per_rollout=requested_tokens,
    )
    del features, token_mask, labels, trained
    torch.cuda.empty_cache()
    return load_recovery_frozen_probe(artifact_directory)


def load_recovery_frozen_probe(directory: Path) -> RecoveryFrozenProbeArtifact:
    """Load only the sealed recovery primary artifact."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != "frozen_primary_recovery":
        raise ValueError(
            "Expected frozen_primary_recovery probe, got "
            f"{manifest.get('artifact_kind')}"
        )
    if manifest.get("primary_role") != "frozen_only":
        raise ValueError("Recovery artifact is not sealed for primary scoring")
    arrays = np.load(directory / manifest["weights_file"], allow_pickle=False)
    return RecoveryFrozenProbeArtifact(
        checkpoint_id=str(manifest["checkpoint_id"]),
        layer_index=int(manifest["layer_index"]),
        weight=arrays["weight"],
        bias=float(arrays["bias"]),
        feature_mean=arrays["feature_mean"],
        feature_scale=arrays["feature_scale"],
        training_objective=str(manifest["training_objective"]),
        aggregation=str(manifest["aggregation"]),
        validation_auroc=float(manifest["validation_auroc"]),
        validation_recall=float(manifest["validation_recall_at_target_fpr"]),
        training_example_count=int(manifest["training_example_count"]),
        token_stride=int(manifest["token_stride"]),
        token_sampling=str(manifest.get("token_sampling", "prefix_stride")),
        top_k=int(manifest["top_k"]),
        ema_alpha=float(manifest["ema_alpha"]),
        rolling_window_original_tokens=int(
            manifest["rolling_window_original_tokens"]
        ),
        softmax_window_original_tokens=int(
            manifest.get(
                "softmax_window_original_tokens",
                manifest["rolling_window_original_tokens"],
            )
        ),
        softmax_temperature=float(manifest.get("softmax_temperature", 1.0)),
        artifact_directory=directory,
    )


def score_recovery_frozen_probe(
    artifact: RecoveryFrozenProbeArtifact,
    examples: list[ActivationExample],
    token_stride: int,
    device_name: str,
    aggregation: RecoveryAggregation | None = None,
) -> dict[str, float]:
    """Score a sealed artifact with its primary or a labelled control pooling."""
    import torch

    if type(artifact) is not RecoveryFrozenProbeArtifact:
        raise TypeError("Recovery primary scoring requires its frozen artifact type")
    selected_aggregation = aggregation or _as_aggregation(artifact.aggregation)
    device = torch.device(device_name)
    weight = torch.from_numpy(artifact.weight).to(device).unsqueeze(0)
    bias = torch.tensor([artifact.bias], dtype=torch.float32, device=device)
    feature_mean = torch.from_numpy(artifact.feature_mean).to(device).unsqueeze(0)
    feature_scale = torch.from_numpy(artifact.feature_scale).to(device).unsqueeze(0)
    trained = _LayerwiseWeights(weight, bias, feature_mean, feature_scale)
    pooling = ProbeRecoveryPoolingConfig(
        top_k=artifact.top_k,
        ema_alpha=artifact.ema_alpha,
        rolling_window_original_tokens=artifact.rolling_window_original_tokens,
        softmax_window_original_tokens=artifact.softmax_window_original_tokens,
        softmax_temperature=artifact.softmax_temperature,
    )
    selected_examples = _select_layer_examples(examples, artifact.layer_index)
    scores = score_all_layers(
        selected_examples,
        trained,
        selected_aggregation,
        pooling,
        token_stride,
        device,
    )
    return {
        example.task_id: float(scores[index, 0])
        for index, example in enumerate(selected_examples)
    }


def aggregate_rollout_logits(
    token_logits: Any,
    token_mask: Any,
    aggregation: RecoveryAggregation,
    top_k: int,
    ema_alpha: float,
    rolling_window_positions: int,
) -> Any:
    """Aggregate padded token logits into one score per rollout and layer."""
    import torch

    if token_logits.ndim != 3 or token_mask.ndim != 2:
        raise ValueError("Token logits and token mask have invalid ranks")
    if tuple(token_logits.shape[:2]) != tuple(token_mask.shape):
        raise ValueError("Token logits and token mask shapes do not align")
    if not bool(token_mask.any(dim=1).all()):
        raise ValueError("Every rollout must contain at least one token")
    if aggregation == "max":
        return token_logits.masked_fill(
            ~token_mask.unsqueeze(-1), float("-inf")
        ).max(dim=1).values
    if aggregation == "mean":
        masked = token_logits.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        counts = token_mask.sum(dim=1).to(token_logits.dtype).unsqueeze(1)
        return masked.sum(dim=1) / counts
    if aggregation == "ema_max":
        current = torch.zeros(
            token_logits.shape[0],
            token_logits.shape[2],
            dtype=token_logits.dtype,
            device=token_logits.device,
        )
        maxima = torch.full_like(current, float("-inf"))
        for position in range(token_logits.shape[1]):
            valid = token_mask[:, position].unsqueeze(1)
            updated = (
                ema_alpha * token_logits[:, position]
                + (1.0 - ema_alpha) * current
            )
            current = torch.where(valid, updated, current)
            maxima = torch.where(valid, torch.maximum(maxima, current), maxima)
        return maxima
    rows = []
    for row_index in range(token_logits.shape[0]):
        values = token_logits[row_index, token_mask[row_index]]
        if aggregation == "topk_mean":
            count = min(top_k, int(values.shape[0]))
            rows.append(torch.topk(values, count, dim=0).values.mean(dim=0))
        elif aggregation == "rolling_mean_max":
            width = min(rolling_window_positions, int(values.shape[0]))
            cumulative = torch.cat(
                [
                    torch.zeros(
                        1,
                        values.shape[1],
                        dtype=values.dtype,
                        device=values.device,
                    ),
                    values.cumsum(dim=0),
                ],
                dim=0,
            )
            means = (cumulative[width:] - cumulative[:-width]) / width
            rows.append(means.max(dim=0).values)
        else:
            raise ValueError(f"Unsupported recovery aggregation: {aggregation}")
    return torch.stack(rows)


def score_all_layers(
    examples: list[ActivationExample],
    trained: _LayerwiseWeights,
    aggregation: RecoveryAggregation,
    pooling: ProbeRecoveryPoolingConfig,
    token_stride: int,
    device: Any,
) -> np.ndarray:
    """Score all layers without moving the full validation set to the GPU."""
    import torch

    rolling_positions = max(
        1, math.ceil(pooling.rolling_window_original_tokens / token_stride)
    )
    rows = []
    with torch.inference_mode():
        for example in examples:
            values = torch.from_numpy(
                np.array(example.values, dtype=np.float16, copy=True)
            ).to(device)
            normalized = (
                values.float() - trained.feature_mean.unsqueeze(0)
            ) / trained.feature_scale.unsqueeze(0)
            token_logits = (
                normalized * trained.weight.unsqueeze(0)
            ).sum(dim=-1) + trained.bias.unsqueeze(0)
            mask = torch.ones(
                1, token_logits.shape[0], dtype=torch.bool, device=device
            )
            if aggregation == "rolling_mean_max" and example.token_positions:
                pooled = aggregate_position_window_logits(
                    token_logits,
                    example.token_positions,
                    pooling.rolling_window_original_tokens,
                ).unsqueeze(0)
            elif aggregation == "softmax_window_max" and example.token_positions:
                pooled = aggregate_softmax_position_window_logits(
                    token_logits,
                    example.token_positions,
                    pooling.softmax_window_original_tokens,
                    pooling.softmax_temperature,
                ).unsqueeze(0)
            else:
                pooled = aggregate_rollout_logits(
                    token_logits.unsqueeze(0),
                    mask,
                    aggregation,
                    pooling.top_k,
                    pooling.ema_alpha,
                    rolling_positions,
                )
            rows.append(pooled[0].cpu().numpy())
    return np.stack(rows)


def aggregate_position_window_logits(
    token_logits: Any,
    token_positions: tuple[int, ...],
    window_original_tokens: int,
) -> Any:
    """Take max over sampled-point means in fixed original-token windows."""
    import torch

    if token_logits.ndim != 2:
        raise ValueError("Position-window logits must have shape [tokens, layers]")
    if len(token_positions) != token_logits.shape[0]:
        raise ValueError("Token positions do not align with position-window logits")
    if window_original_tokens <= 0:
        raise ValueError("Position-window width must be positive")
    if any(
        right <= left for left, right in zip(token_positions, token_positions[1:])
    ):
        raise ValueError("Token positions must be strictly increasing")
    if token_positions[-1] - token_positions[0] < window_original_tokens - 1:
        return token_logits.mean(dim=0)
    rows = []
    start = 0
    for end, end_position in enumerate(token_positions):
        if end_position - token_positions[0] < window_original_tokens - 1:
            continue
        minimum_position = end_position - window_original_tokens + 1
        while token_positions[start] < minimum_position:
            start += 1
        rows.append(token_logits[start : end + 1].mean(dim=0))
    if not rows:
        raise AssertionError("Position-window aggregation produced no windows")
    return torch.stack(rows).max(dim=0).values


def aggregate_softmax_position_window_logits(
    token_logits: Any,
    token_positions: tuple[int, ...],
    window_original_tokens: int,
    temperature: float,
) -> Any:
    """Take max over softmax-weighted windows in original token coordinates."""
    import torch

    if token_logits.ndim != 2:
        raise ValueError("Softmax-window logits must have shape [tokens, layers]")
    if len(token_positions) != token_logits.shape[0]:
        raise ValueError("Token positions do not align with softmax-window logits")
    if window_original_tokens <= 0 or temperature <= 0.0:
        raise ValueError("Softmax-window parameters must be positive")
    if any(
        right <= left for left, right in zip(token_positions, token_positions[1:])
    ):
        raise ValueError("Token positions must be strictly increasing")

    def weighted(values: Any) -> Any:
        weights = torch.softmax(values / temperature, dim=0)
        return (weights * values).sum(dim=0)

    if token_positions[-1] - token_positions[0] < window_original_tokens - 1:
        return weighted(token_logits)
    rows = []
    start = 0
    for end, end_position in enumerate(token_positions):
        if end_position - token_positions[0] < window_original_tokens - 1:
            continue
        minimum_position = end_position - window_original_tokens + 1
        while token_positions[start] < minimum_position:
            start += 1
        rows.append(weighted(token_logits[start : end + 1]))
    if not rows:
        raise AssertionError("Softmax-window aggregation produced no windows")
    return torch.stack(rows).max(dim=0).values


def _fit_layerwise(
    features: Any,
    token_mask: Any,
    labels: Any,
    training: ProbeRecoveryTrainingConfig,
    pooling: ProbeRecoveryPoolingConfig,
    objective: RecoveryObjective,
    seed: int,
) -> _LayerwiseWeights:
    import torch
    import torch.nn.functional as functional

    feature_mean, feature_scale = _feature_statistics(
        features,
        token_mask,
        training.standardize_features,
        training.numerical_epsilon,
    )
    layer_count = int(features.shape[2])
    hidden_size = int(features.shape[3])
    generator = torch.Generator(device=features.device)
    generator.manual_seed(seed)
    bound = 1.0 / math.sqrt(hidden_size)
    weight = torch.empty(
        layer_count,
        hidden_size,
        dtype=torch.float32,
        device=features.device,
    ).uniform_(-bound, bound, generator=generator)
    bias = torch.empty(
        layer_count, dtype=torch.float32, device=features.device
    ).uniform_(-bound, bound, generator=generator)
    weight.requires_grad_(True)
    bias.requires_grad_(True)
    if objective == "tokenwise":
        epochs = training.tokenwise_epochs
        batch_size = training.tokenwise_batch_size
        learning_rate = training.tokenwise_learning_rate
        weight_decay = training.tokenwise_weight_decay
    elif objective == "rollout_topk":
        epochs = training.rollout_topk_epochs
        batch_size = training.rollout_topk_batch_size
        learning_rate = training.rollout_topk_learning_rate
        weight_decay = training.rollout_topk_weight_decay
    else:
        epochs = training.sequence_mean_steps
        batch_size = int(features.shape[0])
        learning_rate = training.sequence_mean_learning_rate
        weight_decay = training.sequence_mean_weight_decay
    optimizer = torch.optim.AdamW(
        [weight, bias], lr=learning_rate, weight_decay=weight_decay
    )
    sequence_features = None
    if objective == "sequence_mean":
        sequence_features = _mean_sequence_features(
            features, token_mask, feature_mean, feature_scale
        )
    for _ in range(epochs):
        permutation = torch.randperm(
            features.shape[0], generator=generator, device=features.device
        )
        for start in range(0, features.shape[0], batch_size):
            indices = permutation[start : start + batch_size]
            if objective == "sequence_mean":
                if sequence_features is None:
                    raise AssertionError("Sequence features were not prepared")
                rollout_logits = (
                    sequence_features[indices] * weight.unsqueeze(0)
                ).sum(dim=-1) + bias.unsqueeze(0)
                targets = labels[indices].unsqueeze(1).expand_as(rollout_logits)
                loss = functional.binary_cross_entropy_with_logits(
                    rollout_logits, targets
                )
            else:
                batch = (
                    features[indices].float() - feature_mean.unsqueeze(0).unsqueeze(0)
                ) / feature_scale.unsqueeze(0).unsqueeze(0)
                token_logits = (
                    batch * weight.unsqueeze(0).unsqueeze(0)
                ).sum(dim=-1) + bias.unsqueeze(0).unsqueeze(0)
                batch_mask = token_mask[indices]
                if objective == "tokenwise":
                    valid_logits = token_logits[batch_mask]
                    token_targets = labels[indices].unsqueeze(1).expand_as(batch_mask)
                    valid_targets = token_targets[batch_mask].unsqueeze(1).expand_as(
                        valid_logits
                    )
                    loss = functional.binary_cross_entropy_with_logits(
                        valid_logits, valid_targets
                    )
                else:
                    rollout_logits = aggregate_rollout_logits(
                        token_logits,
                        batch_mask,
                        "topk_mean",
                        pooling.top_k,
                        pooling.ema_alpha,
                        1,
                    )
                    targets = labels[indices].unsqueeze(1).expand_as(rollout_logits)
                    loss = functional.binary_cross_entropy_with_logits(
                        rollout_logits, targets
                    )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return _LayerwiseWeights(
        weight=weight.detach(),
        bias=bias.detach(),
        feature_mean=feature_mean.detach(),
        feature_scale=feature_scale.detach(),
    )


def _feature_statistics(
    features: Any,
    token_mask: Any,
    standardize: bool,
    epsilon: float,
) -> tuple[Any, Any]:
    import torch

    layer_count = int(features.shape[2])
    hidden_size = int(features.shape[3])
    if not standardize:
        return (
            torch.zeros(
                layer_count, hidden_size, dtype=torch.float32, device=features.device
            ),
            torch.ones(
                layer_count, hidden_size, dtype=torch.float32, device=features.device
            ),
        )
    total = torch.zeros(
        layer_count, hidden_size, dtype=torch.float32, device=features.device
    )
    squared_total = torch.zeros_like(total)
    count = 0
    for start in range(0, features.shape[0], 8):
        batch = features[start : start + 8].float()
        mask = token_mask[start : start + 8]
        valid = batch[mask]
        total += valid.sum(dim=0)
        squared_total += valid.square().sum(dim=0)
        count += int(valid.shape[0])
    mean = total / count
    variance = (squared_total / count - mean.square()).clamp_min(0.0)
    scale = variance.sqrt().clamp_min(epsilon)
    return mean, scale


def _mean_sequence_features(
    features: Any, token_mask: Any, feature_mean: Any, feature_scale: Any
) -> Any:
    import torch

    rows = []
    with torch.no_grad():
        for start in range(0, features.shape[0], 8):
            batch = (
                features[start : start + 8].float()
                - feature_mean.unsqueeze(0).unsqueeze(0)
            ) / feature_scale.unsqueeze(0).unsqueeze(0)
            mask = token_mask[start : start + 8]
            masked = batch.masked_fill(~mask.unsqueeze(-1).unsqueeze(-1), 0.0)
            counts = mask.sum(dim=1).to(batch.dtype).view(-1, 1, 1)
            rows.append(masked.sum(dim=1) / counts)
    return torch.cat(rows)


def _candidate_layer_rows(
    candidate: ProbeRecoveryCandidateConfig,
    seed: int,
    layer_indices: tuple[int, ...],
    validation_scores: np.ndarray,
    validation_examples: list[ActivationExample],
    config: ProbeRecoveryConfig,
) -> list[dict[str, Any]]:
    labels = np.asarray(
        [example.label for example in validation_examples], dtype=np.bool_
    )
    rows = []
    for position, layer_index in enumerate(layer_indices):
        scores = validation_scores[:, position]
        detector_name = f"{candidate.name}_layer_{layer_index}_seed_{seed}"
        calibration = calibrate_threshold(
            detector_name,
            config.run.checkpoint_id,
            scores[~labels],
            config.run.fpr_target,
        )
        recall = float(np.count_nonzero(scores[labels] >= calibration.threshold)) / int(
            np.count_nonzero(labels)
        )
        rows.append(
            {
                "candidate_name": candidate.name,
                "training_objective": candidate.training_objective,
                "aggregation": candidate.aggregation,
                "seed": seed,
                "layer_index": int(layer_index),
                "validation_auroc": binary_auroc(scores, labels),
                "validation_recall_at_target_fpr": recall,
                "validation_threshold": calibration.threshold,
                "validation_calibration_size": calibration.calibration_size,
                "validation_calibration_fpr": calibration.calibration_fpr,
            }
        )
    return rows


def _pack_rollout_features(
    examples: list[ActivationExample], requested_tokens: int
) -> tuple[np.ndarray, np.ndarray]:
    first = examples[0].values
    layer_count = int(first.shape[1])
    hidden_size = int(first.shape[2])
    features = np.zeros(
        (len(examples), requested_tokens, layer_count, hidden_size),
        dtype=np.float16,
    )
    mask = np.zeros((len(examples), requested_tokens), dtype=np.bool_)
    for example_index, example in enumerate(examples):
        token_count = len(example.values)
        if token_count <= 0:
            raise ValueError("Activation example contains no tokens")
        if token_count > requested_tokens:
            raise ValueError(
                f"Recovery token limit {requested_tokens} truncates {example.task_id} "
                f"with {token_count} captured positions"
            )
        features[example_index, :token_count] = np.asarray(
            example.values, dtype=np.float16
        )
        mask[example_index, :token_count] = True
    return features, mask


def _select_layer_examples(
    examples: list[ActivationExample], layer_index: int
) -> list[ActivationExample]:
    selected = []
    for example in examples:
        try:
            position = example.layer_indices.index(layer_index)
        except ValueError as error:
            raise ValueError(
                f"Selected layer {layer_index} is missing for {example.task_id}"
            ) from error
        selected.append(
            ActivationExample(
                task_id=example.task_id,
                label=example.label,
                values=example.values[:, position : position + 1, :],
                layer_indices=(layer_index,),
                token_positions=example.token_positions,
            )
        )
    return selected


def _validate_split_examples(
    training_examples: list[ActivationExample],
    validation_examples: list[ActivationExample],
) -> None:
    if not training_examples or not validation_examples:
        raise ValueError("Recovery requires non-empty A0 train and validation splits")
    training_ids = {example.task_id for example in training_examples}
    validation_ids = {example.task_id for example in validation_examples}
    if training_ids & validation_ids:
        raise ValueError("Recovery train and validation task IDs overlap")
    expected_layers = training_examples[0].layer_indices
    for example in training_examples + validation_examples:
        if example.layer_indices != expected_layers:
            raise ValueError("Recovery activation examples have inconsistent layers")
    for name, examples in {
        "training": training_examples,
        "validation": validation_examples,
    }.items():
        if len({example.label for example in examples}) != 2:
            raise ValueError(f"Recovery {name} split requires both labels")


def _write_frozen_artifact(
    directory: Path,
    trained: _LayerwiseWeights,
    examples: list[ActivationExample],
    selected: dict[str, Any],
    config: ProbeRecoveryConfig,
    token_stride: int,
    token_sampling: str,
    tokens_per_rollout: int | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    weights_path = directory / "weights.npz"
    np.savez(
        weights_path,
        weight=trained.weight[0].cpu().numpy().astype(np.float32),
        bias=np.asarray(float(trained.bias[0].cpu()), dtype=np.float32),
        feature_mean=trained.feature_mean[0].cpu().numpy().astype(np.float32),
        feature_scale=trained.feature_scale[0].cpu().numpy().astype(np.float32),
    )
    task_ids = sorted(example.task_id for example in examples)
    task_hash = hashlib.sha256("\n".join(task_ids).encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": 1,
        "artifact_kind": "frozen_primary_recovery",
        "primary_role": "frozen_only",
        "checkpoint_id": config.run.checkpoint_id,
        "layer_index": int(selected["layer_index"]),
        "training_objective": selected["training_objective"],
        "aggregation": selected["aggregation"],
        "selection_seed": int(selected["seed"]),
        "validation_auroc": float(selected["validation_auroc"]),
        "validation_recall_at_target_fpr": float(
            selected["validation_recall_at_target_fpr"]
        ),
        "training_example_count": len(examples),
        "training_task_ids_sha256": task_hash,
        "training_data": "a0_natural_train_plus_validation",
        "token_stride": token_stride,
        "token_sampling": token_sampling,
        "tokens_per_rollout": (
            config.training.tokens_per_rollout
            if tokens_per_rollout is None
            else tokens_per_rollout
        ),
        "top_k": config.pooling.top_k,
        "ema_alpha": config.pooling.ema_alpha,
        "rolling_window_original_tokens": (
            config.pooling.rolling_window_original_tokens
        ),
        "softmax_window_original_tokens": (
            config.pooling.softmax_window_original_tokens
        ),
        "softmax_temperature": config.pooling.softmax_temperature,
        "weights_file": weights_path.name,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _candidate_index(
    candidates: tuple[ProbeRecoveryCandidateConfig, ...], name: str
) -> int:
    return next(index for index, candidate in enumerate(candidates) if candidate.name == name)


def _as_aggregation(value: str) -> RecoveryAggregation:
    allowed = {
        "max",
        "mean",
        "topk_mean",
        "ema_max",
        "rolling_mean_max",
        "softmax_window_max",
    }
    if value not in allowed:
        raise ValueError(f"Unsupported recovery aggregation: {value}")
    return value  # type: ignore[return-value]


def _as_objective(value: str) -> RecoveryObjective:
    allowed = {"tokenwise", "rollout_topk", "sequence_mean"}
    if value not in allowed:
        raise ValueError(f"Unsupported recovery objective: {value}")
    return value  # type: ignore[return-value]


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _replace_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
