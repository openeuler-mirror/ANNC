"""Communication block: contracts, graph rewriting, transport and runtime."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Mapping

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
    TargetCallConnectedValidator,
    TargetCallTransformer,
    TargetCommunicationPlan,
    TargetCommunicationPlanner,
    TargetCommunicationPlanValidator,
    TensorConsumerRef,
)
from annc_partition.communication.target.op_spec import CommunicationOpSpec, option_values_from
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
        op_spec: Any = None,
        options: Mapping[str, int] | None = None,
    ) -> ConnectedPlan:
        """Rewrite both sides for the calls of a plan, then recheck them.

        Region calls become ``AnncRemoteCall`` nodes. A target call is written
        from the operator description next to the model, which ``op_spec``
        replaces, and ``options`` gives one integer per non-host target for
        the attributes the description sources from options.
        """
        source_model = getattr(validated, "model", None) or model
        if self.granularity is SplitGranularity.TARGET:
            return self._insert_target(
                source_model, validated, custom_ops, op_spec, options
            )
        if op_spec is not None or options:
            raise CommunicationContractError(
                "an operator description and options apply to target granularity "
                "only; use plan() to inspect a target call without them"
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

    @staticmethod
    def _insert_target(
        source_model: Any,
        validated: Any,
        custom_ops: Any,
        op_spec: Any,
        options: Mapping[str, int] | None,
    ) -> ConnectedPlan:
        op_spec = CommunicationOpSpec.require(source_model, op_spec)
        plan = TargetCommunicationPlanner().plan(
            source_model, validated, custom_ops=custom_ops
        )
        callees = {call.callee for call in plan.calls}
        stray = sorted(set(options or {}) - callees)
        if stray:
            raise CommunicationContractError(
                "options name targets without a call: " + ", ".join(stray)
            )
        values = option_values_from(op_spec, plan.calls, options or {})
        connected = TargetCallTransformer().connect(
            source_model, validated, plan, op_spec=op_spec, options=values
        )
        report = TargetCallConnectedValidator().validate(
            source_model, validated, connected, op_spec=op_spec, options=values
        )
        if report.errors:
            raise CommunicationValidationError(report)
        logger.info(
            "communication: calls=%d callees=%s op=%s",
            len(plan.calls),
            ",".join(sorted(callees)),
            op_spec.call_op.op_type,
        )
        logger.warning(
            "communication plan validated (deployable=false); runtime "
            "execution and numeric comparison are not verified"
        )
        return replace(connected, report=report)
