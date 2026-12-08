"""Quota enforcement module for TaskFlow sample service."""

from __future__ import annotations


def is_within_quota(current_usage: int, plan_limit: int) -> bool:
    """Return True when current_usage does not exceed plan_limit."""
    if plan_limit < 0:
        raise ValueError("plan_limit must be non-negative")
    return current_usage <= plan_limit
