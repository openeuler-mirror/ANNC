"""Domain error taxonomy for the partitioning spike stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from annc_partition.validate.validator import ValidationReport


class PlannerError(RuntimeError):
    """Base class for every annc_partition domain error."""


class PartitionSpecError(PlannerError):
    """JSON, schema, model fingerprint, or unit reference error."""


class PartitionResolveError(PlannerError):
    """Node assignment or control-flow expansion failure."""


class PartitionValidationError(PlannerError):
    """Candidate failed independent validation; carries the full report."""

    def __init__(self, report: "ValidationReport") -> None:
        summary = ", ".join(
            f"{error.code}: {error.subject}" for error in report.errors[:5]
        )
        more = "" if len(report.errors) <= 5 else f" (+{len(report.errors) - 5} more)"
        super().__init__(f"partition validation failed: {summary}{more}")
        self.report = report


class CommunicationContractError(PlannerError):
    """Invocation contract cannot be derived from the declared interface."""


class CommunicationCapabilityError(PlannerError):
    """A region needs a capability the first version does not support."""


class CommunicationTransformError(PlannerError):
    """The caller or callee graph cannot be rewritten without cheating."""


class CommunicationValidationError(PlannerError):
    """Communication plan or transformed graph failed independent checks."""

    def __init__(self, report: "ValidationReport") -> None:
        summary = ", ".join(
            f"{error.code}: {error.subject}" for error in report.errors[:5]
        )
        more = "" if len(report.errors) <= 5 else f" (+{len(report.errors) - 5} more)"
        super().__init__(f"communication validation failed: {summary}{more}")
        self.report = report


def stable_json_bytes(payload: Any) -> bytes:
    """Serialize payload as deterministic, byte-stable JSON."""
    import json

    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
