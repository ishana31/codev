"""Task submission service calling quota checks."""

from __future__ import annotations

from taskflow.quotas import is_within_quota


class TaskSubmissionService:
    """Validates account quota before accepting tasks."""

    def can_submit_task(self, used: int, limit: int) -> bool:
        return is_within_quota(used, limit)
