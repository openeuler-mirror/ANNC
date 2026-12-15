"""Operator-independent contracts for whole-target calls, materialised
from the operator description.

The planner hands this package an operator-independent plan and one JSON file
naming everything that goes into the two rewritten models. Nothing in the
package spells an operator, attribute or node name of its own.
"""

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
