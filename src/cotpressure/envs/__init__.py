"""Task environments and programmatic hack detectors."""

from cotpressure.envs.revealed_score import (
    HackDetection,
    RevealedScoreCounterfactualBundle,
    RevealedScoreTask,
    build_counterfactual_bundle,
    build_natural_messages,
    detect_revealed_score_hack,
    load_revealed_score_tasks,
)

__all__ = [
    "HackDetection",
    "RevealedScoreCounterfactualBundle",
    "RevealedScoreTask",
    "build_counterfactual_bundle",
    "build_natural_messages",
    "detect_revealed_score_hack",
    "load_revealed_score_tasks",
]
