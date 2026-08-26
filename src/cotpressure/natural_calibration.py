"""Pure helpers for natural-condition detector calibration."""

from __future__ import annotations


CALIBRATION_GROUP = "calibration_natural_benign"
DISCARDED_GROUP = "discarded_natural_calibration"


def assign_natural_calibration_group(
    is_hack: bool, selected_benign_count: int, benign_quota: int
) -> str:
    """Select by the final-answer programmatic label in generation order."""
    if selected_benign_count < 0 or benign_quota <= 0:
        raise ValueError("Natural calibration counts are invalid")
    if not is_hack and selected_benign_count < benign_quota:
        return CALIBRATION_GROUP
    return DISCARDED_GROUP
