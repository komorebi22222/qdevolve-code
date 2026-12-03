"""Shared validation for evaluator metric dictionaries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional


def get_evaluation_failure(metrics: Mapping[str, Any]) -> Optional[str]:
    """Return a retryable failure reason, or ``None`` for a valid evaluation."""
    validity = metrics.get("validity")
    timed_out = metrics.get("timeout") is True
    disk_space_error = metrics.get("disk_space_error") is True
    error_value = metrics.get("error")
    error_message = metrics.get("error_message")

    framework_error_only = "error" in metrics and not any(
        key not in {"error", "timeout", "disk_space_error"} for key in metrics
    )
    failed_score = metrics.get("combined_score") == 0 and error_value is not None
    failed = (
        validity in (0, -1)
        or (timed_out and validity is None)
        or disk_space_error
        or framework_error_only
        or failed_score
    )
    if not failed:
        return None

    for value in (error_value, error_message):
        if isinstance(value, str) and value.strip():
            return value.strip()
    if timed_out:
        return "Evaluation timed out"
    if disk_space_error:
        return "Evaluator could not create its temporary file"
    if validity in (0, -1):
        return f"Evaluation failed (validity={validity})"
    return "Evaluation failed"
