"""Security firewall and repo-affinity exports."""

from codev.security.affinity import AffinityVerdict, check_repo_ticket_affinity
from codev.security.citadel import (
    Citadel,
    DiffAuditReport,
    GuardrailViolationError,
    SanitizedInput,
    SecretFinding,
)

__all__ = [
    "AffinityVerdict",
    "Citadel",
    "DiffAuditReport",
    "GuardrailViolationError",
    "SanitizedInput",
    "SecretFinding",
    "check_repo_ticket_affinity",
]
