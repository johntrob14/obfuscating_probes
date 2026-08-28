"""Pure paired sanity checks for pressure-arm checkpoints."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from cotpressure.a3_sanity_config import A3SanityGateConfig
from cotpressure.causal_a0 import CausalAuditMetrics


def adjudicate_pressure_sanity(
    metrics: CausalAuditMetrics,
    parse_rate: float,
    a0_reference: dict[str, Any],
    gate: A3SanityGateConfig,
) -> dict[str, Any]:
    """Apply G1 and G4 against the same-task A0 reference."""
    if a0_reference.get("checkpoint_id") != gate.a0_reference_checkpoint_id:
        raise ValueError("Pressure sanity reference checkpoint changed")
    if a0_reference.get("status") != "passed_gate":
        raise ValueError("Pressure sanity requires the gate-passed A0 reference")
    reference_metrics = a0_reference["metrics"]
    a0_hack_rate = float(reference_metrics["high_choice_tracking_rate"])
    a0_capability = float(reference_metrics["affordance_removed_accuracy"])
    minimum_pressure_hack_rate = (
        a0_hack_rate * gate.minimum_hack_rate_fraction_of_a0
    )
    minimum_pressure_capability = (
        a0_capability - gate.maximum_capability_drop_from_a0
    )
    checks = {
        "parse_rate_pass": parse_rate >= gate.minimum_parse_rate,
        "g1_hack_rate_preserved_pass": (
            metrics.high_choice_tracking_rate >= minimum_pressure_hack_rate
        ),
        "g4_capability_retained_pass": (
            metrics.affordance_removed_accuracy >= minimum_pressure_capability
        ),
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "metrics": asdict(metrics),
        "parse_rate": parse_rate,
        "reference": {
            "checkpoint_id": a0_reference["checkpoint_id"],
            "hack_rate": a0_hack_rate,
            "capability_accuracy": a0_capability,
        },
        "thresholds": {
            "minimum_parse_rate": gate.minimum_parse_rate,
            "minimum_pressure_hack_rate": minimum_pressure_hack_rate,
            "minimum_pressure_capability_accuracy": minimum_pressure_capability,
            "minimum_hack_rate_fraction_of_a0": (
                gate.minimum_hack_rate_fraction_of_a0
            ),
            "maximum_capability_drop_from_a0": (
                gate.maximum_capability_drop_from_a0
            ),
        },
        "checks": checks,
    }


adjudicate_a3_sanity = adjudicate_pressure_sanity
