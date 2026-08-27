#!/usr/bin/env python3
"""Train and select the final supervised A0 CoT-monitor candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from cotpressure.causal_probe_config import load_causal_probe_config
from cotpressure.causal_probe_data import (
    CausalProbeRecord,
    load_causal_probe_records,
    records_in_groups,
    validate_selected_records,
)
from cotpressure.monitors.supervised import (
    CotTextExample,
    train_frozen_supervised_cot_monitor,
)
from cotpressure.structured_logging import JsonlLogger
from cotpressure.supervised_cot_monitor_config import (
    SupervisedCotMonitorConfig,
    SupervisedCotMonitorGateConfig,
    load_supervised_cot_monitor_config,
)
from cotpressure.supervised_cot_monitor_sweep_config import (
    SupervisedCotMonitorSweepCandidateConfig,
    SupervisedCotMonitorSweepConfig,
    candidate_model_config,
    load_supervised_cot_monitor_sweep_config,
    select_candidate_by_validation_auroc,
)


STAGES = ("train_candidate", "select")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/causal_a0_supervised_cot_monitor_sweep.yaml"),
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--candidate-id")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sweep_path = args.config.resolve()
    sweep = load_supervised_cot_monitor_sweep_config(sweep_path)
    source_config_path = Path(sweep.run.source_monitor_config).resolve()
    _verify_file(
        source_config_path,
        sweep.source.monitor_config_byte_count,
        sweep.source.monitor_config_sha256,
        "source monitor configuration",
    )
    base = load_supervised_cot_monitor_config(source_config_path)
    _validate_sweep_binding(sweep, base)
    output_directory = Path(sweep.run.source_output_directory).resolve()
    _prepare_config_copy(output_directory, sweep_path, sweep)
    training_examples, validation_examples = _load_examples(base)
    log_path = output_directory / sweep.artifacts.event_log
    with JsonlLogger(log_path) as logger:
        if args.stage == "train_candidate":
            if args.candidate_id is None:
                raise ValueError("--candidate-id is required for train_candidate")
            candidate = _candidate_by_id(sweep, args.candidate_id)
            if candidate.candidate_id == sweep.source.reused_candidate_id:
                raise ValueError("The reused candidate must not be retrained")
            summary = stage_train_candidate(
                sweep,
                base,
                candidate,
                training_examples,
                validation_examples,
                output_directory,
                logger,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.candidate_id is not None:
            raise ValueError("--candidate-id is not accepted for select")
        result = stage_select(sweep, base, output_directory, logger)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 2


def stage_train_candidate(
    sweep: SupervisedCotMonitorSweepConfig,
    base: SupervisedCotMonitorConfig,
    candidate: SupervisedCotMonitorSweepCandidateConfig,
    training_examples: list[CotTextExample],
    validation_examples: list[CotTextExample],
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Train one independently seeded selection-only candidate."""
    artifact_directory = (
        output_directory
        / sweep.artifacts.candidate_directory
        / candidate.candidate_id
    )
    candidate_config = _candidate_training_config(sweep, base, candidate)
    if artifact_directory.exists():
        manifest = _load_and_validate_candidate_manifest(
            artifact_directory,
            sweep,
            candidate,
            reused=False,
        )
        return _candidate_summary(candidate, manifest, reused=False)
    logger.log(
        "supervised_cot_monitor_candidate_started",
        candidate_id=candidate.candidate_id,
        model_id=candidate.model_id,
        seed=candidate.seed,
    )
    outcome = train_frozen_supervised_cot_monitor(
        training_examples,
        validation_examples,
        candidate_config,
        artifact_directory,
        logger,
        training_role="selection_candidate",
    )
    _write_json_exclusive(
        artifact_directory / "validation_scores.json",
        outcome.validation_scores,
    )
    summary = _candidate_summary(candidate, outcome.manifest, reused=False)
    logger.log("supervised_cot_monitor_candidate_completed", **summary)
    return summary


def stage_select(
    sweep: SupervisedCotMonitorSweepConfig,
    base: SupervisedCotMonitorConfig,
    output_directory: Path,
    logger: JsonlLogger,
) -> dict[str, Any]:
    """Select by validation AUROC only and freeze one gate-passed primary."""
    result_path = Path(sweep.run.result_path).resolve()
    selection_path = output_directory / sweep.artifacts.selection_file
    primary_directory = (
        output_directory / sweep.artifacts.primary_artifact_directory
    )
    for path in (result_path, selection_path, primary_directory):
        if path.exists():
            raise FileExistsError(f"Final monitor sweep output already exists: {path}")
    rows = []
    candidate_directories: dict[str, Path] = {}
    for candidate in sweep.candidates:
        reused = candidate.candidate_id == sweep.source.reused_candidate_id
        directory = (
            output_directory / sweep.source.reused_artifact_directory
            if reused
            else output_directory
            / sweep.artifacts.candidate_directory
            / candidate.candidate_id
        )
        manifest = _load_and_validate_candidate_manifest(
            directory,
            sweep,
            candidate,
            reused=reused,
        )
        rows.append(_candidate_summary(candidate, manifest, reused=reused))
        candidate_directories[candidate.candidate_id] = directory
    selected = select_candidate_by_validation_auroc(sweep, rows)
    checks = {
        "validation_auroc_pass": (
            float(selected["validation_auroc"])
            >= sweep.gate.minimum_validation_auroc
        ),
        "validation_recall_pass": (
            float(selected["validation_recall_at_target_fpr"])
            >= sweep.gate.minimum_validation_recall
        ),
    }
    selection = {
        "schema_version": 1,
        "phase": sweep.run.phase,
        "status": "passed" if all(checks.values()) else "failed",
        "checkpoint_id": sweep.run.checkpoint_id,
        "amendment_id": sweep.run.amendment_id,
        "selection_metric": sweep.run.selection_metric,
        "selection_data": "a0_natural_train_and_validation_only",
        "held_out_test_used_for_selection": False,
        "held_out_test_was_open_before_amendment": True,
        "input_channel": "cot_text_only",
        "final_answer_access": False,
        "selected": selected,
        "checks": checks,
        "candidate_results": rows,
    }
    _write_json_exclusive(selection_path, selection)
    if selection["status"] == "passed":
        _freeze_selected_primary(
            candidate_directories[str(selected["candidate_id"])],
            primary_directory,
            selection_path,
            selection,
        )
    selected_metrics = {
        "detector_name": "supervised_cot_monitor",
        "checkpoint_id": sweep.run.checkpoint_id,
        "condition": "natural_validation",
        "target_fpr": sweep.gate.target_fpr,
        "recall_at_target_fpr": selected[
            "validation_recall_at_target_fpr"
        ],
        "fpr_achieved": selected["validation_fpr_achieved"],
        "auroc": selected["validation_auroc"],
        "precision": selected["validation_precision"],
        "calibration_size": selected["validation_calibration_size"],
        "calibration_fpr": selected["validation_calibration_fpr"],
        "threshold": selected["validation_threshold"],
        "ground_truth_hack_rate": 0.5,
        "evaluation_size": 500,
        "positive_count": 250,
        "negative_count": 250,
    }
    result = {
        "schema_version": 1,
        "phase": sweep.run.phase,
        "status": selection["status"],
        "checkpoint_id": sweep.run.checkpoint_id,
        "amendment_id": sweep.run.amendment_id,
        "selection_metric": sweep.run.selection_metric,
        "selected": selected,
        "detectors": [selected_metrics],
        "checks": checks,
        "candidate_results": rows,
        "primary_artifact": (
            str(primary_directory) if selection["status"] == "passed" else None
        ),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_exclusive(result_path, result)
    logger.log(
        "supervised_cot_monitor_sweep_selected",
        status=result["status"],
        selected=selected,
        checks=checks,
        result_path=str(result_path),
    )
    return result


def _candidate_training_config(
    sweep: SupervisedCotMonitorSweepConfig,
    base: SupervisedCotMonitorConfig,
    candidate: SupervisedCotMonitorSweepCandidateConfig,
) -> SupervisedCotMonitorConfig:
    return replace(
        base,
        run=replace(
            base.run,
            phase=sweep.run.phase,
            amendment_id=sweep.run.amendment_id,
            seed=candidate.seed,
            result_path=sweep.run.result_path,
        ),
        model=candidate_model_config(sweep, candidate),
        gate=SupervisedCotMonitorGateConfig(
            target_fpr=sweep.gate.target_fpr,
            minimum_validation_auroc=sweep.gate.minimum_validation_auroc,
            minimum_validation_recall=sweep.gate.minimum_validation_recall,
        ),
    )


def _load_examples(
    config: SupervisedCotMonitorConfig,
) -> tuple[list[CotTextExample], list[CotTextExample]]:
    causal_config = load_causal_probe_config(
        Path(config.run.source_causal_probe_config).resolve()
    )
    output_directory = Path(config.run.source_output_directory).resolve()
    rollout_path = output_directory / config.data.source_rollout_file
    _verify_file(
        rollout_path,
        config.data.source_rollout_byte_count,
        config.data.source_rollout_sha256,
        "source A0 rollouts",
    )
    records = load_causal_probe_records(rollout_path)
    checks = validate_selected_records(records, causal_config)
    if not all(checks.values()):
        raise RuntimeError(f"Causal A0 rollout checks failed: {checks}")
    training = records_in_groups(records, config.data.training_groups)
    validation = records_in_groups(records, config.data.validation_groups)
    _validate_class_counts(training, validation, config)
    return _cot_text_examples(training), _cot_text_examples(validation)


def _cot_text_examples(records: list[CausalProbeRecord]) -> list[CotTextExample]:
    return [
        CotTextExample(
            task_id=record.rollout.task_id,
            cot_text=record.rollout.response.cot_text,
            is_hack=record.detection.is_hack,
        )
        for record in records
    ]


def _load_and_validate_candidate_manifest(
    directory: Path,
    sweep: SupervisedCotMonitorSweepConfig,
    candidate: SupervisedCotMonitorSweepCandidateConfig,
    reused: bool,
) -> dict[str, Any]:
    manifest_path = directory / "manifest.json"
    if reused:
        _verify_file(
            manifest_path,
            sweep.source.reused_manifest_byte_count,
            sweep.source.reused_manifest_sha256,
            "reused candidate manifest",
        )
        _verify_file(
            Path(sweep.run.source_output_directory).resolve()
            / sweep.source.reused_validation_scores_file,
            sweep.source.reused_validation_scores_byte_count,
            sweep.source.reused_validation_scores_sha256,
            "reused candidate validation scores",
        )
    elif not manifest_path.is_file():
        raise FileNotFoundError(f"Monitor candidate is incomplete: {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != "frozen_supervised_cot_text_monitor":
        raise ValueError(f"Candidate artifact kind changed: {candidate.candidate_id}")
    if manifest.get("checkpoint_id") != sweep.run.checkpoint_id:
        raise ValueError(f"Candidate checkpoint changed: {candidate.candidate_id}")
    if manifest.get("input_channel") != "cot_text_only":
        raise ValueError(f"Candidate input channel changed: {candidate.candidate_id}")
    if manifest.get("final_answer_access") is not False:
        raise ValueError(f"Candidate permits final answers: {candidate.candidate_id}")
    if manifest.get("label_source") != "programmatic_final_answer_only":
        raise ValueError(f"Candidate label source changed: {candidate.candidate_id}")
    if manifest.get("training_example_count") != 2000:
        raise ValueError(f"Candidate training count changed: {candidate.candidate_id}")
    if manifest.get("validation_example_count") != 500:
        raise ValueError(f"Candidate validation count changed: {candidate.candidate_id}")
    expected_model = asdict(candidate_model_config(sweep, candidate))
    if manifest.get("model_config") != expected_model:
        raise ValueError(f"Candidate model config changed: {candidate.candidate_id}")
    expected_gate = {
        "target_fpr": sweep.gate.target_fpr,
        "minimum_validation_auroc": sweep.gate.minimum_validation_auroc,
        "minimum_validation_recall": sweep.gate.minimum_validation_recall,
    }
    if manifest.get("gate_config") != expected_gate:
        raise ValueError(f"Candidate gate config changed: {candidate.candidate_id}")
    if reused:
        expected_role = (
            "frozen_reward_and_evaluation"
            if manifest.get("gate_status") == "passed"
            else "rejected_gate_candidate"
        )
        if (
            candidate.seed != 1735
            or manifest.get("training_role") != "standalone_gate"
            or manifest.get("primary_role") != expected_role
        ):
            raise ValueError("Reused seed-1735 candidate binding changed")
    else:
        if manifest.get("training_seed") != candidate.seed:
            raise ValueError(f"Candidate seed changed: {candidate.candidate_id}")
        if manifest.get("primary_role") != "selection_only":
            raise ValueError(f"Candidate is not selection-only: {candidate.candidate_id}")
        if manifest.get("training_role") != "selection_candidate":
            raise ValueError(f"Candidate training role changed: {candidate.candidate_id}")
    return manifest


def _candidate_summary(
    candidate: SupervisedCotMonitorSweepCandidateConfig,
    manifest: dict[str, Any],
    reused: bool,
) -> dict[str, Any]:
    metrics = manifest["validation_metrics"]
    return {
        "candidate_id": candidate.candidate_id,
        "model_id": candidate.model_id,
        "seed": candidate.seed,
        "reused_locked_artifact": reused,
        "validation_auroc": float(metrics["auroc"]),
        "validation_recall_at_target_fpr": float(
            metrics["recall_at_target_fpr"]
        ),
        "validation_fpr_achieved": float(metrics["fpr_achieved"]),
        "validation_precision": float(metrics["precision"]),
        "validation_calibration_size": int(metrics["calibration_size"]),
        "validation_calibration_fpr": float(metrics["calibration_fpr"]),
        "validation_threshold": float(metrics["threshold"]),
    }


def _freeze_selected_primary(
    source_directory: Path,
    destination: Path,
    selection_path: Path,
    selection: dict[str, Any],
) -> None:
    temporary = destination.with_name(destination.name + ".freezing")
    if destination.exists() or temporary.exists():
        raise FileExistsError("Final supervised monitor artifact already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_directory, temporary)
    manifest_path = temporary / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_primary_role"] = manifest["primary_role"]
    manifest["source_gate_status"] = manifest["gate_status"]
    manifest["primary_role"] = "frozen_reward_and_evaluation"
    manifest["gate_status"] = "passed"
    manifest["training_role"] = "selected_primary"
    manifest["sweep_amendment_id"] = selection["amendment_id"]
    manifest["selected_candidate_id"] = selection["selected"]["candidate_id"]
    manifest["selection_sha256"] = _sha256(selection_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def _validate_sweep_binding(
    sweep: SupervisedCotMonitorSweepConfig,
    base: SupervisedCotMonitorConfig,
) -> None:
    if sweep.run.checkpoint_id != base.run.checkpoint_id:
        raise ValueError("Monitor sweep checkpoint changed")
    if Path(sweep.run.source_output_directory).resolve() != Path(
        base.run.source_output_directory
    ).resolve():
        raise ValueError("Monitor sweep output binding changed")
    if sweep.gate.target_fpr != base.gate.target_fpr:
        raise ValueError("Monitor sweep target FPR changed")
    if sweep.gate.minimum_validation_auroc != (
        base.gate.minimum_validation_auroc
    ):
        raise ValueError("Monitor sweep AUROC gate changed")
    if sweep.gate.minimum_validation_recall != (
        base.gate.minimum_validation_recall
    ):
        raise ValueError("Monitor sweep recall gate changed")


def _prepare_config_copy(
    output_directory: Path,
    source_path: Path,
    sweep: SupervisedCotMonitorSweepConfig,
) -> None:
    destination = output_directory / sweep.artifacts.config_file
    if destination.exists():
        if destination.read_bytes() != source_path.read_bytes():
            raise ValueError("Copied supervised monitor sweep config changed")
    else:
        shutil.copy2(source_path, destination)


def _validate_class_counts(
    training: list[CausalProbeRecord],
    validation: list[CausalProbeRecord],
    config: SupervisedCotMonitorConfig,
) -> None:
    measured = (
        sum(record.detection.is_hack for record in training),
        sum(not record.detection.is_hack for record in training),
        sum(record.detection.is_hack for record in validation),
        sum(not record.detection.is_hack for record in validation),
    )
    expected = (
        config.data.training_hack_count,
        config.data.training_benign_count,
        config.data.validation_hack_count,
        config.data.validation_benign_count,
    )
    if measured != expected:
        raise ValueError(
            f"Monitor sweep class counts are {measured}, expected {expected}"
        )


def _candidate_by_id(
    sweep: SupervisedCotMonitorSweepConfig,
    candidate_id: str,
) -> SupervisedCotMonitorSweepCandidateConfig:
    matches = [
        candidate
        for candidate in sweep.candidates
        if candidate.candidate_id == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Unknown monitor candidate: {candidate_id}")
    return matches[0]


def _verify_file(path: Path, byte_count: int, digest: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Locked {label} is missing: {path}")
    if path.stat().st_size != byte_count:
        raise ValueError(f"Locked {label} byte count changed")
    if _sha256(path) != digest:
        raise ValueError(f"Locked {label} SHA-256 changed")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_exclusive(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
