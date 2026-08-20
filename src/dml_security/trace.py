"""Shared, JSON/CSV-friendly observability records for decentralized runs."""

from __future__ import annotations

from collections.abc import Mapping


TRACE_FIELDS = (
    "loss",
    "accuracy",
    "consensus_error",
    "worst_client_accuracy",
    "communication_edges",
    "transmitted_bytes",
    "latency_ms",
    "wall_clock_seconds",
)


def trace_record(
    base: Mapping[str, float | int | str],
    *,
    loss: float,
    accuracy: float,
    consensus_error: float,
    worst_client_accuracy: float,
    communication_edges: int,
    transmitted_bytes: int,
    latency_ms: float,
    wall_clock_seconds: float,
) -> dict[str, float | int | str]:
    """Build one stable trace row while retaining legacy test_* aliases."""
    return dict(base) | {
        "loss": loss,
        "accuracy": accuracy,
        "test_loss": loss,
        "test_accuracy": accuracy,
        "consensus_error": consensus_error,
        "worst_client_accuracy": worst_client_accuracy,
        "communication_edges": communication_edges,
        "transmitted_bytes": transmitted_bytes,
        "latency_ms": latency_ms,
        "wall_clock_seconds": wall_clock_seconds,
    }
