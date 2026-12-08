"""Communication block: contracts, graph rewriting, transport and runtime."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from annc_partition.common.errors import CommunicationValidationError
from annc_partition.communication.lower import (
    CommunicationPlanner,
    plan_contracts,
    resolve_interface,
)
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

logger = logging.getLogger(__name__)

__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_DTYPES",
    "CallInput",
    "CallOutput",
    "CalleeIdentity",
    "CommunicationGraphTransformer",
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
    "normalise_shape",
    "resolve_interface",
]


class CommunicationInserter:
    """Thin facade: lower, transform and independently validate one plan."""

    def insert(
        self,
        model: Any,
        validated: Any,
        *,
        custom_ops: Any = None,
    ) -> ConnectedPlan:
        source_model = getattr(validated, "model", None) or model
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
