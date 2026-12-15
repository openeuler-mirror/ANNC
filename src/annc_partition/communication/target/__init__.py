"""Operator-independent contracts for whole-target calls."""

from .plan import (
    TARGET_SCHEMA_VERSION,
    BoundaryTensor,
    ControlEdgeRef,
    TargetCall,
    TargetCommunicationPlan,
    TensorConsumerRef,
)
from .planner import TargetCommunicationPlanner
from .validate import TargetCommunicationPlanValidator

__all__ = [
    "TARGET_SCHEMA_VERSION",
    "BoundaryTensor",
    "ControlEdgeRef",
    "TargetCall",
    "TargetCommunicationPlan",
    "TargetCommunicationPlanner",
    "TargetCommunicationPlanValidator",
    "TensorConsumerRef",
]
