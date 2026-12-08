"""Unit tests for TaskFlow quota policy."""

from __future__ import annotations

import pytest
from taskflow.quotas import is_within_quota
from taskflow.service import TaskSubmissionService


def test_quota_within_and_exceeding_limit() -> None:
    svc = TaskSubmissionService()
    assert svc.can_submit_task(10, 10) is True
    assert svc.can_submit_task(11, 10) is False


def test_negative_limit_raises() -> None:
    with pytest.raises(ValueError):
        is_within_quota(0, -1)
