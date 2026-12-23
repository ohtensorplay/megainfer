"""Thin convenience bindings for ``tp_observability.jsonlog`` under the ``megainfer`` service."""

from __future__ import annotations

from tp_observability.jsonlog import (
    HumanLogFormatter,
    JsonLogFormatter,
    LATENCY_BUCKETS_MS,
    configure_logging as _configure_logging,
    histogram_totals,
    labeled_sample,
    log_event,
    observe_latency,
)


def configure_logging(level: str = "INFO") -> None:
    """Configure the ``megainfer`` logger with shared structured formatting."""

    _configure_logging(level, service="megainfer")


__all__ = [
    "HumanLogFormatter",
    "JsonLogFormatter",
    "configure_logging",
    "log_event",
    "LATENCY_BUCKETS_MS",
    "observe_latency",
    "labeled_sample",
    "histogram_totals",
]
