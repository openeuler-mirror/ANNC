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

from .op_spec import (
    CALL_OP_SPEC_DIRNAME,
    CALL_OP_SPEC_FILENAME,
    AttributeSpec,
    BindingRef,
    CallOpSpec,
    CallerNodeSpec,
    CommunicationOpSpec,
    EntryNodeSpec,
    EntrySpec,
    ExtraInput,
    InputAlias,
    IoFileSpec,
    SuffixOverride,
    TensorLiteral,
    io_file_bytes,
    io_file_document,
    option_values_from,
)
from .transform import TargetCallTransformer
from .validate_connected import TargetCallConnectedValidator

__all__ = [
    "AttributeSpec",
    "BindingRef",
    "BoundaryTensor",
    "CALL_OP_SPEC_DIRNAME",
    "CALL_OP_SPEC_FILENAME",
    "CallOpSpec",
    "CallerNodeSpec",
    "CommunicationOpSpec",
    "ControlEdgeRef",
    "EntryNodeSpec",
    "EntrySpec",
    "ExtraInput",
    "InputAlias",
    "IoFileSpec",
    "SuffixOverride",
    "TARGET_SCHEMA_VERSION",
    "TargetCall",
    "TargetCallConnectedValidator",
    "TargetCallTransformer",
    "TargetCommunicationPlan",
    "TargetCommunicationPlanValidator",
    "TargetCommunicationPlanner",
    "TensorConsumerRef",
    "TensorLiteral",
    "io_file_bytes",
    "io_file_document",
    "option_values_from",
]
