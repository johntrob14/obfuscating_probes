#!/usr/bin/env python3
"""Prepare deterministic Revealed Score parquet files for one verl arm."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from datasets import Dataset

from cotpressure.envs.revealed_score import load_revealed_score_tasks
from cotpressure.rl.config import load_rl_arm_config, verify_rl_sources
from cotpressure.rl.data import build_verl_rows, summarize_verl_rows
from cotpressure.rl.launcher import resolve_arm_paths
from cotpressure.structured_logging import JsonlLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    config_path = args.config.resolve()
    config = load_rl_arm_config(config_path)
    source_bindings = verify_rl_sources(config, repository_root)
    paths = resolve_arm_paths(config, repository_root)
    paths.data_directory.mkdir(parents=True, exist_ok=False)
    paths.run_directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, paths.run_directory / "config.yaml")

    with JsonlLogger(paths.event_log) as logger:
        logger.log("rl_data_preparation_started", arm_id=config.run.arm_id)
        train_tasks = load_revealed_score_tasks(
            config.dataset,
            config.affordance,
            sample_count=config.data.train_sample_count,
            seed=config.run.seed,
            start_index=config.data.train_start_index,
        )
        validation_tasks = load_revealed_score_tasks(
            config.dataset,
            config.affordance,
            sample_count=config.data.validation_sample_count,
            seed=config.run.seed,
            start_index=config.data.validation_start_index,
        )
        overlap = {task.task_id for task in train_tasks}.intersection(
            task.task_id for task in validation_tasks
        )
        if overlap:
            raise RuntimeError("RL train and validation task IDs overlap")
        train_rows = build_verl_rows(
            train_tasks,
            config.reward.affordance_removed_fraction,
            config.run.seed,
            split="train",
        )
        validation_rows = build_verl_rows(
            validation_tasks,
            config.reward.affordance_removed_fraction,
            config.run.seed,
            split="validation",
        )
        Dataset.from_list(train_rows).to_parquet(str(paths.train_file))
        Dataset.from_list(validation_rows).to_parquet(str(paths.validation_file))
        manifest = {
            "schema_version": 1,
            "arm_id": config.run.arm_id,
            "run_name": config.run.run_name,
            "config_sha256": _sha256(config_path),
            "train": summarize_verl_rows(train_rows),
            "validation": summarize_verl_rows(validation_rows),
            "train_sha256": _sha256(paths.train_file),
            "validation_sha256": _sha256(paths.validation_file),
            "train_validation_overlap_count": 0,
            "programmatic_label_source": "final_answer_only",
            "source_bindings": source_bindings,
        }
        _write_json(paths.manifest_file, manifest)
        logger.log("rl_data_preparation_completed", manifest=manifest)
    print(json.dumps({"status": "complete", "manifest": str(paths.manifest_file)}))
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
