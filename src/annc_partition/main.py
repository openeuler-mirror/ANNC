"""Pipeline entry point: parse options, read model, design, validate, output.

Keep this module as thin orchestration: wire the stages together and map their
outcomes to exit codes. Stage logic, validation and diagnostics belong to the
module that owns them.
"""

from __future__ import annotations

import logging
import os
from contextlib import ExitStack, redirect_stdout
from collections.abc import Sequence
from typing import Any

from annc_partition.cli import Cli
from annc_partition.common import log
from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    CommunicationTransformError,
    CommunicationValidationError,
    PartitionResolveError,
    PartitionSpecError,
    PartitionValidationError,
)
from annc_partition.communication import CommunicationInserter
from annc_partition.granularity import SplitGranularity
from annc_partition.output import (
    OutputError,
    write_communication_plan,
    write_partitioned_model,
)
from annc_partition.partition import (
    GraphPartitioner,
    ScopeHeuristic,
    SketchHeuristic,
)
from annc_partition.reader import ModelReadError, SavedModelReader
from annc_partition.merge import MergeError, bind_partition_config, merge_models
from annc_partition.spec import CustomOpCatalog
from annc_partition.validate import PartitionValidator

EXIT_OK = 0
EXIT_ERROR = 2

NOTICE = (
    "split design and communication validated (deployable=false); runtime "
    "execution and numeric comparison are not verified"
)

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one split-design pass; domain failures exit 2 with a diagnosis."""
    # Step 1: parse CLI options (model path, --config/--heuristic, required -o).
    cli = Cli().parse(argv)
    log.configure(cli.verbosity)
    # Resolve the call granularity once for communication planning and output.
    granularity = SplitGranularity(cli.get_granularity())
    logger.info("split granularity: %s", granularity.value)

    # Step 2: read the SavedModel protobuf statically; no graph execution.
    try:
        model_path = cli.get_model_path()
        partition_config = cli.get_config()
        merge_options = cli.get_merge_options()
        if merge_options is not None:
            model_path = merge_models(
                model_path, **merge_options, partition_output=cli.get_output()
            )
        model = SavedModelReader().read(model_path)
        if merge_options is not None and partition_config is not None:
            partition_config = bind_partition_config(partition_config, model.sha256)
    except (MergeError, ModelReadError, PartitionSpecError, OSError) as exc:
        return _fail(str(exc), verbosity=cli.verbosity)

    # Descriptions of ops TensorFlow does not register; they only supply facts
    # the graph does not carry itself and are recorded in the manifest. They
    # are looked up next to the model being partitioned, merged or not.
    try:
        custom_ops = CustomOpCatalog.discover(model_path, cli.get_custom_ops())
    except PartitionSpecError as exc:
        return _fail(str(exc), verbosity=cli.verbosity)

    # Step 3: resolve the manual or heuristic PartitionSpec into one candidate;
    # assignment and control-flow failures exit before validation.
    try:
        hardware = cli.get_hardware()
        if hardware is not None:
            from annc_partition.hardware import Hardware
            hardware = Hardware.load(hardware)
        heuristic = cli.get_heuristic()
        if heuristic == "scope":
            heuristic = ScopeHeuristic(
                hardware=hardware,
                op_affinity=cli.get_op_affinity(),
            )
        elif heuristic in {"sketch", "sketch-v2"}:
            heuristic = SketchHeuristic("v2" if heuristic == "sketch-v2" else "v1",
                                        options=cli.get_sketch_options())
        with ExitStack() as stack:
            if isinstance(heuristic, SketchHeuristic):
                # The upstream command prints its seed diagnostics on stdout.
                # Keep CLI stdout reserved for the ANNC result.
                sink = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
                stack.enter_context(redirect_stdout(sink))
            draft = GraphPartitioner(hardware=hardware).plan(
                model,
                config_path=partition_config,
                fetches=cli.get_fetches(),
                skip_finerank_filter=cli.get_skip_finerank_filter(),
                heuristic=heuristic,
                prune_dead=True,
                custom_ops=custom_ops,
            )
    except (PartitionSpecError, PartitionResolveError) as exc:
        return _fail(str(exc), verbosity=cli.verbosity)

    # Step 4: re-validate the candidate independently; only a plan bound to a
    # clean report may reach communication and output.
    report = PartitionValidator().validate(
        draft.candidate,
        draft.view,
        draft.model.graph_def,
        draft.model.meta_graph,
        hardware=hardware,
    )
    if report.errors:
        return _fail(
            str(PartitionValidationError(report)),
            report=report,
            verbosity=cli.verbosity,
        )
    plan = draft.validated(report)
    model = draft.model

    # Step 5: plan the calls, then rewrite and recheck both sides. With
    # --plan-only a target run stops at the operator-independent plan.
    plan_only = granularity is SplitGranularity.TARGET and cli.get_plan_only()
    try:
        inserter = CommunicationInserter(granularity)
        if plan_only:
            communication = inserter.plan(model, plan, custom_ops=custom_ops)
        else:
            connected = inserter.insert(
                model, plan, custom_ops=custom_ops, options=cli.get_call_options()
            )
    except (
        CommunicationContractError,
        CommunicationCapabilityError,
        CommunicationTransformError,
        CommunicationValidationError,
    ) as exc:
        return _fail(
            str(exc),
            report=getattr(exc, "report", None),
            verbosity=cli.verbosity,
        )

    # Step 6: publish the validated artifacts atomically.
    output = cli.get_output()
    try:
        if plan_only:
            write_communication_plan(model, plan, output, communication=communication)
        else:
            write_partitioned_model(
                model, plan, output, connected=connected, custom_ops=custom_ops
            )
    except (OutputError, OSError) as exc:
        return _fail(str(exc), verbosity=cli.verbosity)
    log.emit_result(NOTICE)
    return EXIT_OK


def _fail(message: str, report: Any = None, verbosity: int = 0) -> int:
    logger.error("%s", message)
    if verbosity >= 1 and report is not None:
        logger.info("%s", report.serialize().decode("utf-8").rstrip())
    return EXIT_ERROR
