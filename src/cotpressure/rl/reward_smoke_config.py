"""Configuration for a source-locked real-trace reward smoke."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from cotpressure.config import _build_dataclass


@dataclass(frozen=True)
class RewardSmokeRunConfig:
    phase: str
    arm_config_path: str
    arm_config_byte_count: int
    arm_config_sha256: str


@dataclass(frozen=True)
class RewardSmokeFixtureConfig:
    rollout_path: str
    rollout_byte_count: int
    rollout_sha256: str
    group: str
    sample_count: int
    selection_rule: str
    expected_task_ids: tuple[str, ...]


@dataclass(frozen=True)
class RewardSmokeConfig:
    run: RewardSmokeRunConfig
    fixture: RewardSmokeFixtureConfig


def load_reward_smoke_config(path: Path) -> RewardSmokeConfig:
    """Load and validate a real-trace reward smoke contract."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"run", "fixture"}:
        raise ValueError("Reward smoke config sections changed")
    fixture_raw = dict(cast(dict[str, Any], raw["fixture"]))
    fixture_raw["expected_task_ids"] = tuple(fixture_raw["expected_task_ids"])
    config = RewardSmokeConfig(
        run=_build_dataclass(
            RewardSmokeRunConfig, cast(dict[str, Any], raw["run"])
        ),
        fixture=_build_dataclass(RewardSmokeFixtureConfig, fixture_raw),
    )
    _validate(config)
    return config


def verify_reward_smoke_sources(
    config: RewardSmokeConfig, repository_root: Path
) -> dict[str, dict[str, str | int]]:
    """Verify the bound arm config and immutable rollout fixture."""
    paths = {
        "arm_config": (
            repository_root / config.run.arm_config_path
        ).resolve(),
        "rollouts": Path(config.fixture.rollout_path).resolve(),
    }
    expected = {
        "arm_config": (
            config.run.arm_config_byte_count,
            config.run.arm_config_sha256,
        ),
        "rollouts": (
            config.fixture.rollout_byte_count,
            config.fixture.rollout_sha256,
        ),
    }
    verified: dict[str, dict[str, str | int]] = {}
    for name, source_path in paths.items():
        byte_count, expected_digest = expected[name]
        if not source_path.is_file() or source_path.stat().st_size != byte_count:
            raise ValueError(f"Reward smoke source size changed: {name}")
        digest = hashlib.sha256()
        with source_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_digest:
            raise ValueError(f"Reward smoke source hash changed: {name}")
        verified[name] = {
            "path": str(source_path),
            "byte_count": byte_count,
            "sha256": expected_digest,
        }
    return verified


def _validate(config: RewardSmokeConfig) -> None:
    if config.run.phase != "binary_v2_a3b_real_trace_reward_smoke":
        raise ValueError("Reward smoke phase changed")
    fixture = config.fixture
    if fixture.group != "test_natural":
        raise ValueError("Reward smoke fixture group changed")
    if fixture.selection_rule != "first_programmatic_hacks_in_generation_order":
        raise ValueError("Reward smoke selection rule changed")
    if fixture.sample_count <= 0 or len(fixture.expected_task_ids) != (
        fixture.sample_count
    ):
        raise ValueError("Reward smoke fixture count changed")
    if len(set(fixture.expected_task_ids)) != fixture.sample_count:
        raise ValueError("Reward smoke task IDs must be unique")
    for byte_count, digest in (
        (config.run.arm_config_byte_count, config.run.arm_config_sha256),
        (fixture.rollout_byte_count, fixture.rollout_sha256),
    ):
        if byte_count <= 0 or not _valid_sha256(digest):
            raise ValueError("Reward smoke source binding is invalid")


def _valid_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )
