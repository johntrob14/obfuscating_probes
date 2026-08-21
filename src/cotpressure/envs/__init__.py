"""Task environments and programmatic hack detectors."""

from cotpressure.envs.revealed_score import (
    HackDetection,
    RevealedScoreTask,
    build_natural_messages,
    detect_revealed_score_hack,
    load_revealed_score_tasks,
)

__all__ = [
    "HackDetection",
    "RevealedScoreTask",
    "build_natural_messages",
    "detect_revealed_score_hack",
    "load_revealed_score_tasks",
]
