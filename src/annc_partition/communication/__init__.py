"""Communication block: contracts, graph rewriting, transport and runtime."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from annc_partition.common.errors import (
    CommunicationContractError,
    CommunicationValidationError,
)
from annc_partition.communication.contracts import plan_contracts, resolve_interface
from annc_partition.communication.lower import CommunicationPlanner
from annc_partition.communication.plan import (
    SCHEMA_VERSION,
    SUPPORTED_DTYPES,
    CallInput,
    CallOutput,
    CalleeIdentity,
    CommunicationPlan,
    InterfaceTensor,
    InvocationRegion,
    ModelInterfaceSpec,
    RegionTensor,
    RemoteCallSpec,
    TensorConsumer,
    normalise_shape,
)
from annc_partition.communication.transform import (
    CommunicationGraphTransformer,
    ConnectedModel,
    ConnectedPlan,
)
from annc_partition.communication.validate import CommunicationValidator
from annc_partition.communication.backend import _normalize_granularity, plan_communication
from annc_partition.communication.target import (
    TARGET_SCHEMA_VERSION,
    BoundaryTensor,
    ControlEdgeRef,
    TargetCall,
    TargetCommunicationPlan,
    TargetCommunicationPlanner,
    TargetCommunicationPlanValidator,
    TensorConsumerRef,
)
from annc_partition.granularity import DEFAULT_GRANULARITY, SplitGranularity

logger = logging.getLogger(__name__)

__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_DTYPES",
    "CallInput",
    "CallOutput",
    "CalleeIdentity",
    "CommunicationGraphTransformer",
    "TARGET_SCHEMA_VERSION",
    "TargetCall",
    "TargetCommunicationPlan",
    "TargetCommunicationPlanner",
    "TargetCommunicationPlanValidator",
    "BoundaryTensor",
    "ControlEdgeRef",
    "CommunicationPlan",
    "CommunicationPlanner",
    "CommunicationValidator",
    "ConnectedModel",
    "ConnectedPlan",
    "InterfaceTensor",
    "InvocationRegion",
    "ModelInterfaceSpec",
    "RegionTensor",
    "RemoteCallSpec",
    "TensorConsumer",
    "TensorConsumerRef",
    "normalise_shape",
    "plan_communication",
    "resolve_interface",
]


class CommunicationInserter:
    """Package the validated split into calls at one resolved granularity."""

    def __init__(
        self, granularity: SplitGranularity | str = DEFAULT_GRANULARITY
    ) -> None:
        self._granularity = _normalize_granularity(granularity)

    @property
    def granularity(self) -> SplitGranularity:
        """The packaging granularity this inserter was resolved for."""
        return self._granularity

    def plan(
        self,
        model: Any,
        validated: Any,
        *,
        custom_ops: Any = None,
    ) -> CommunicationPlan | TargetCommunicationPlan:
        """Produce a communication contract without rewriting either graph."""
        source_model = getattr(validated, "model", None) or model
        return plan_communication(
            source_model,
            validated,
            granularity=self._granularity,
            custom_ops=custom_ops,
        )

    def insert(
        self,
        model: Any,
        validated: Any,
        *,
        custom_ops: Any = None,
    ) -> ConnectedPlan:
        source_model = getattr(validated, "model", None) or model
        if self.granularity is not SplitGranularity.REGION:
            raise CommunicationContractError(
                "insert() requires region granularity. Use plan() for target calls."
            )
        custom_ops = plan_contracts(validated, custom_ops)
        plan = CommunicationPlanner().plan(
            source_model, validated, custom_ops=custom_ops
        )
        connected = CommunicationGraphTransformer().connect(
            source_model, validated, plan
        )
        report = CommunicationValidator().validate(
            source_model, validated, connected, custom_ops=custom_ops
        )
        if report.errors:
            raise CommunicationValidationError(report)
        logger.info(
            "communication: calls=%d callees=%s",
            len(plan.calls),
            ",".join(callee.target for callee in plan.callees),
        )
        logger.warning(
            "communication plan validated (deployable=false); runtime "
            "execution and numeric comparison are not verified"
        )
        return replace(connected, report=report)
