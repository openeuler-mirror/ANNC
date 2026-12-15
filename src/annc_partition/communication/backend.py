"""Granularity-selected communication plan producer."""

from __future__ import annotations

from typing import Any, Union

from annc_partition.common.errors import CommunicationContractError
from annc_partition.communication.target import (
    TargetCommunicationPlan,
    TargetCommunicationPlanner,
)
from annc_partition.communication.lower import CommunicationPlanner
from annc_partition.communication.plan import CommunicationPlan
from annc_partition.granularity import DEFAULT_GRANULARITY, SplitGranularity
from annc_partition.partition.partition import ValidatedPlan
from annc_partition.reader.reader import SavedModelFile


CommunicationPlanResult = Union[CommunicationPlan, TargetCommunicationPlan]


def _normalize_granularity(granularity: SplitGranularity | str) -> SplitGranularity:
    try:
        return SplitGranularity(granularity)
    except ValueError as exc:
        raise CommunicationContractError(
            f"unsupported granularity {granularity!r}"
        ) from exc


def plan_communication(
    model: SavedModelFile,
    validated: ValidatedPlan,
    *,
    granularity: SplitGranularity | str = DEFAULT_GRANULARITY,
    custom_ops: Any = None,
) -> CommunicationPlanResult:
    """Return a static plan at the requested granularity."""
    if _normalize_granularity(granularity) is SplitGranularity.TARGET:
        return TargetCommunicationPlanner().plan(model, validated, custom_ops=custom_ops)
    return CommunicationPlanner().plan(model, validated, custom_ops=custom_ops)
