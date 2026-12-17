"""Materialize validated static or connected plans as independent SavedModels."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from annc_partition.common.errors import (
    CommunicationCapabilityError,
    CommunicationContractError,
    PlannerError,
    stable_json_bytes,
)
from annc_partition.communication.contracts import plan_contracts
from annc_partition.communication.target import (
    TargetCommunicationPlan,
    TargetCommunicationPlanValidator,
)
from annc_partition.granularity import SplitGranularity
from annc_partition.common.graph_metadata import (
    filter_collections,
    reference_present as _reference_present,
    tensor_node as _tensor_node,
    tensor_port as _tensor_port,
)
from annc_partition.output.viewer import partition_graph_bytes
from annc_partition.output.deployment import (
    DeviceBindingError,
    bind_saved_model,
    prepare_bindings,
)
from annc_partition.partition import ValidatedPlan, spec_sha256
from annc_partition.partition.spec import is_valid_target_id
from annc_partition.reader import SavedModelFile
from annc_partition.reader.interface import interface_mapping_sha256

if TYPE_CHECKING:
    from annc_partition.communication.transform import ConnectedPlan

logger = logging.getLogger(__name__)

_RESOURCE_DIRS = ("variables", "assets", "assets.extra")
_MODEL_FILENAME = "saved_model.pb"
_BINDING_FILENAME = "device-binding.json"
#: What a side directory keeps for the model itself. An I/O file with one of
#: these names would overwrite the model or collide with its resources.
_RESERVED_SIDE_NAMES = frozenset((_MODEL_FILENAME, _BINDING_FILENAME, *_RESOURCE_DIRS))

class OutputError(PlannerError):
    """Materialization failure; no partial output is claimed."""


@dataclass(frozen=True)
class SideSummary:
    """Deterministic facts about one written SavedModel side."""

    saved_model_sha256: str
    compute_node_count: int
    infrastructure_node_count: int
    boundary_inputs: tuple[str, ...]
    signatures_removed: tuple[str, ...]
    collections_removed: tuple[str, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "saved_model_sha256": self.saved_model_sha256,
            "compute_node_count": self.compute_node_count,
            "infrastructure_node_count": self.infrastructure_node_count,
            "boundary_inputs": list(self.boundary_inputs),
            "signatures_removed": list(self.signatures_removed),
            "collections_removed": list(self.collections_removed),
        }


@dataclass(frozen=True)
class _StaticSideSummary(SideSummary):
    boundary_input_map: tuple[tuple[str, str], ...] = ()
    boundary_input_shapes: tuple[tuple[str, tuple | None], ...] = ()

    def to_json_dict(self) -> dict[str, Any]:
        return {
            **super().to_json_dict(),
            "boundary_input_map": dict(self.boundary_input_map),
            "boundary_input_shapes": {
                name: list(shape) if shape is not None else None
                for name, shape in self.boundary_input_shapes
            },
        }


def write_partitioned_model(
    model: SavedModelFile,
    plan: ValidatedPlan,
    output_dir: str | Path,
    *,
    connected: "ConnectedPlan | None" = None,
    device_bindings: Any = None,
    custom_ops: Any = None,
) -> Path:
    """Atomically export partitions before or after communication rewriting.

    With no connected plan, construct static target graphs with Placeholder
    inputs. Otherwise write the supplied connected models and communication
    audit artifacts unchanged. Static exports require explicit local device
    bindings; communication placement is handled separately. Both forms keep
    deployable=false.
    """
    if connected is None and not isinstance(plan, ValidatedPlan):
        raise OutputError("static export requires a ValidatedPlan")
    if custom_ops is None:
        custom_ops = getattr(plan, "custom_ops", None)
    source_model = plan.model if plan.model is not None else model
    bindings = None
    hardware = plan.hardware
    # Either way, the model at hand is the one the plan was cut from.
    _check_model_identity(
        source_model, plan, "static export" if connected is None else "connected export"
    )
    if connected is None:
        try:
            bindings = prepare_bindings(plan, hardware, device_bindings)
        except DeviceBindingError as exc:
            raise OutputError(str(exc)) from exc
    else:
        _check_connected(plan, connected)
    target = Path(output_dir)
    _ensure_available(target, source_model.path)
    with _stage_output(target) as staging:
        sides = _write_sides(source_model, plan, staging, connected, bindings, hardware)
        (staging / "partition-spec.json").write_bytes(
            plan.candidate.spec.serialize()
        )
        report_bytes = plan.serialize()
        (staging / "validation-report.json").write_bytes(report_bytes)
        graph_bytes = _partition_graph(source_model, plan)
        (staging / "partition-graph.json").write_bytes(graph_bytes)
        notes = [
            "cross-target tensors are exposed as Placeholder inputs; no "
            "communication protocol is selected",
            "deployable stays false until communication insertion and "
            "numeric validation",
        ] if connected is None else [
            _call_note(connected.plan),
            "communication-plan.json is deployment-free; endpoints are supplied "
            "by each container at startup",
            "deployable stays false until a two-container run reports "
            "numerically validated outputs",
        ]
        manifest = {
            "source": {
                "path": source_model.path,
                "sha256": source_model.sha256,
                "size_bytes": source_model.size_bytes,
            },
            "graph_sha256": plan.graph_sha256,
            "tags": list(plan.tags),
            "host": plan.candidate.host,
            "partition_spec_sha256": spec_sha256(plan.candidate.spec),
            "validation_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "partition_graph_sha256": hashlib.sha256(graph_bytes).hexdigest(),
            "deployable": False,
            "sides": {
                side: summary.to_json_dict()
                for side, (summary, _) in sides.items()
            },
            "resources": {
                side: resources for side, (_, resources) in sides.items()
            },
            "notes": notes,
        }
        if custom_ops is not None:
            manifest["custom_ops"] = custom_ops.to_json_dict()
        if connected is None:
            manifest['device_bindings'] = {}
            for side in sides:
                artifact_bytes = (staging / side / 'device-binding.json').read_bytes()
                artifact = json.loads(artifact_bytes)
                manifest['device_bindings'][side] = {
                    'machine_id': artifact['machine_id'],
                    'devices': artifact['devices'],
                    'generated_device_id': artifact['generated_device_id'],
                    'generated_node_count': len(artifact['generated_nodes']),
                    'artifact_sha256': hashlib.sha256(artifact_bytes).hexdigest(),
                    'unresolved_shared_node_count': len(artifact['unresolved_shared_nodes']),
                }
            notes.append('device declarations are bound offline; device visibility, initialization and execution remain unverified')
        if connected is not None:
            (staging / "communication-plan.json").write_bytes(
                connected.plan.serialize()
            )
            manifest["interface"] = {
                "source": connected.plan.interface.source,
                "signature_name": connected.plan.interface.signature_name,
                "mapping_sha256": interface_mapping_sha256(
                    connected.plan.interface
                ),
            }
            manifest["communication"] = _communication_summary(connected)
        if plan.pruned_nodes:
            manifest["pruning"] = {
                "dead_node_count": len(plan.pruned_nodes),
                "dead_node_sha256": hashlib.sha256(
                    stable_json_bytes(list(plan.pruned_nodes))
                ).hexdigest(),
            }
            if connected is not None:
                roots = (
                    "the resolved public interface"
                    if plan.resolved_interface is not None
                    else "SignatureDef outputs"
                )
                notes.append(
                    f"{len(plan.pruned_nodes)} dead node(s) unreachable from "
                    f"{roots} were pruned before partitioning"
                )
        if custom_ops is not None:
            origin = custom_ops.path or "an in-memory description"
            notes.append(
                f"{len(custom_ops.ops)} custom op(s) are described by {origin}; "
                "their declared outputs may cross boundaries"
            )
        (staging / "output-manifest.json").write_bytes(
            stable_json_bytes(manifest)
        )
    if connected is None:
        logger.info("wrote static SavedModels to %s (deployable=false)", target)
    else:
        logger.info("wrote connected SavedModels to %s", target)
    return target


def write_communication_plan(
    model: SavedModelFile,
    plan: ValidatedPlan,
    output_dir: str | Path,
    *,
    communication: TargetCommunicationPlan,
    granularity: SplitGranularity = SplitGranularity.TARGET,
    custom_ops: Any = None,
) -> Path:
    """Publish a validated target plan with its cut and audit evidence."""
    if granularity is not SplitGranularity.TARGET or not isinstance(
        communication, TargetCommunicationPlan
    ):
        raise OutputError("expected a target communication plan")
    source_model = plan.model if plan.model is not None else model
    _check_model_identity(source_model, plan, "plan-only export")
    try:
        custom_ops = plan_contracts(plan, custom_ops)
        TargetCommunicationPlanValidator().validate(
            source_model, plan, communication, custom_ops=custom_ops
        )
    except (CommunicationContractError, CommunicationCapabilityError) as exc:
        raise OutputError(str(exc)) from exc
    target = Path(output_dir)
    _ensure_available(target, source_model.path)
    with _stage_output(target) as staging:
        (staging / "partition-spec.json").write_bytes(
            plan.candidate.spec.serialize()
        )
        report_bytes = plan.serialize()
        (staging / "validation-report.json").write_bytes(report_bytes)
        graph_bytes = _partition_graph(source_model, plan)
        (staging / "partition-graph.json").write_bytes(graph_bytes)
        plan_bytes = communication.serialize()
        (staging / "communication-plan.json").write_bytes(plan_bytes)
        notes = [
            "communication-plan.json is deployment-free; endpoints are supplied "
            "by each container at startup",
            "no target SavedModel was generated: this stage stops at the cut and "
            "the call contract",
            "deployable stays false until a downstream adapter materializes both "
            "sides and a two-container run reports numerically validated outputs",
        ]
        if plan.pruned_nodes:
            roots = (
                "the resolved public interface"
                if plan.resolved_interface is not None
                else "SignatureDef outputs"
            )
            notes.append(
                f"{len(plan.pruned_nodes)} dead node(s) unreachable from "
                f"{roots} were pruned before partitioning"
            )
        manifest: dict[str, Any] = {
            "source": {
                "path": source_model.path,
                "sha256": source_model.sha256,
                "size_bytes": source_model.size_bytes,
            },
            "graph_sha256": plan.graph_sha256,
            "tags": list(plan.tags),
            "host": plan.candidate.host,
            "split_granularity": granularity.value,
            "interface": {
                "source": communication.interface.source,
                "signature_name": communication.interface.signature_name,
                "mapping_sha256": interface_mapping_sha256(
                    communication.interface
                ),
            },
            "partition_spec_sha256": spec_sha256(plan.candidate.spec),
            "validation_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "partition_graph_sha256": hashlib.sha256(graph_bytes).hexdigest(),
            "deployable": False,
            "communication": {
                "kind": "target",
                "schema_version": communication.schema_version,
                "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                "partition_spec_sha256": communication.partition_spec_sha256,
                "call_count": len(communication.calls),
                "call_ids": [call.id for call in communication.calls],
                "validated": True,
            },
            "notes": notes,
            "states": {
                "partition_validated": True,
                "communication_validated": True,
                "models_generated": False,
                "runtime_ready": False,
                "numerically_validated": False,
            },
        }
        if plan.pruned_nodes:
            manifest["pruning"] = {
                "dead_node_count": len(plan.pruned_nodes),
                "dead_node_sha256": hashlib.sha256(
                    stable_json_bytes(list(plan.pruned_nodes))
                ).hexdigest(),
            }
        if custom_ops is not None:
            manifest["custom_ops"] = custom_ops.to_json_dict()
        (staging / "output-manifest.json").write_bytes(
            stable_json_bytes(manifest)
        )
    logger.info("wrote communication plan artifacts to %s", target)
    logger.warning(
        "communication plan written without target models (deployable=false); "
        "downstream materialization and runtime execution are not verified"
    )
    return target


@contextmanager
def _stage_output(target: Path):
    """Publish beside the destination and clean up only our own staging directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = _staging_directory(target)
    try:
        yield staging
        # Replacing an empty directory is atomic and never removes a nonempty one.
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _staging_directory(target: Path) -> Path:
    """A new directory beside ``target`` that only this run writes into.

    It is made the way any directory is, so the umask, not the staging step,
    decides who may enter the published output; a name already in use is
    never taken over.
    """
    while True:
        staging = target.parent / f".{target.name}.tmp-{secrets.token_hex(4)}"
        try:
            staging.mkdir()
        except FileExistsError:
            continue
        return staging


def _check_connected(plan: ValidatedPlan, connected: "ConnectedPlan") -> None:
    """Write a connected plan only with its own cut and a clean recheck.

    The model bytes are opaque here, so what ties them to ``plan`` is the
    identity their own plan records and the digest each side claims. A side
    that could not be placed on disk is refused before anything is staged.
    """
    recorded = connected.plan
    if (
        recorded.graph_sha256 != plan.graph_sha256
        or recorded.partition_spec_sha256 != spec_sha256(plan.candidate.spec)
    ):
        raise OutputError(
            "the connected models were rewritten from another model or cut; "
            "pass the ValidatedPlan they were built from"
        )
    targets = [item.target for item in connected.models]
    for item in connected.models:
        _safe_side_name(item.target)
        _checked_io_file(item, connected, item.target)
        if hashlib.sha256(item.saved_model_bytes).hexdigest() != item.sha256:
            raise OutputError(
                f"{item.target}: saved_model_sha256 does not describe the "
                "rewritten model bytes"
            )
    repeated = sorted({side for side in targets if targets.count(side) > 1})
    if repeated:
        raise OutputError(f"target {repeated[0]!r} appears more than once")
    if connected.report is None or connected.report.errors:
        raise OutputError(
            "the connected plan was not rechecked clean; validate it before "
            "writing it"
        )


def _safe_side_name(side: str) -> None:
    if not is_valid_target_id(side):
        raise OutputError(
            f"target id {side!r} is not a safe output directory name"
        )


def _partition_graph(source_model: SavedModelFile, plan: ValidatedPlan) -> bytes:
    """The graph JSON; a node left outside every side is an output fault."""
    try:
        return partition_graph_bytes(source_model, plan)
    except PlannerError as exc:
        raise OutputError(str(exc)) from exc


def _check_model_identity(model: SavedModelFile, plan: ValidatedPlan, export: str) -> None:
    """The model is the one the validated plan and its spec were cut from.

    ``export`` names the writer in the two diagnoses.
    """
    if not (model.sha256 == plan.graph_sha256
            == plan.candidate.spec.graph_sha256):
        raise OutputError(
            f"{export} model identity must match the validated plan and spec"
        )
    source_tags = set(model.tags)
    spec_tags = plan.candidate.spec.tags
    if (source_tags != set(plan.tags)
            or spec_tags is not None and source_tags != set(spec_tags)
            or source_tags != set(model.meta_graph.meta_info_def.tags)):
        raise OutputError(
            f"{export} tags must match the selected model, validated plan "
            "and spec"
        )


def _call_note(plan: Any) -> str:
    """How a connected plan closed its cross-target tensors."""
    if isinstance(plan, TargetCommunicationPlan):
        return (
            "call nodes written from the operator description replace "
            "cross-target Placeholder inputs"
        )
    return "AnncRemoteCall nodes replace cross-target Placeholder inputs"


def _communication_summary(connected: "ConnectedPlan") -> dict[str, Any]:
    plan = connected.plan
    summary: dict[str, Any] = {
        "schema_version": plan.schema_version,
        "plan_sha256": plan.sha256(),
        "partition_spec_sha256": plan.partition_spec_sha256,
        "call_count": len(plan.calls),
        "call_ids": [call.id for call in plan.calls],
        "op_names": _call_node_names(connected),
        "callees": _callees(connected),
        "models": {
            item.target: item.to_json_dict() for item in connected.models
        },
        "states": {
            "partition_validated": True,
            "communication_validated": True,
            "runtime_ready": False,
            "numerically_validated": False,
        },
    }
    if isinstance(plan, TargetCommunicationPlan):
        summary["kind"] = "target"
    if connected.report is not None:
        report_bytes = connected.report.serialize()
        summary["validation_report_sha256"] = hashlib.sha256(
            report_bytes
        ).hexdigest()
        summary["validated"] = not connected.report.errors
    return summary


def _call_node_names(connected: "ConnectedPlan") -> list[str]:
    """The call nodes of a connected plan, in plan order.

    A region plan names them. A target plan leaves them to the rewrite, which
    records them on the model that holds them.
    """
    plan = connected.plan
    if isinstance(plan, TargetCommunicationPlan):
        return [name for item in connected.models for name in item.call_nodes]
    return [call.call_node for call in plan.calls]


def _callees(connected: "ConnectedPlan") -> list[dict[str, Any]]:
    """The non-host side of every call with the hash of its rewritten model."""
    plan = connected.plan
    if isinstance(plan, TargetCommunicationPlan):
        return [
            {"target": item.target, "model_sha256": item.sha256}
            for item in connected.models
            if item.target != plan.host
        ]
    return [callee.to_json_dict() for callee in plan.callees]


def _ensure_available(target: Path, model_path: str) -> None:
    source_dir = Path(model_path).parent.resolve()
    if target.resolve() == source_dir:
        raise OutputError(
            f"{target}: output directory must differ from the input model directory"
        )
    if not target.exists():
        return
    if not target.is_dir():
        raise OutputError(f"{target}: exists and is not a directory")
    if any(target.iterdir()):
        raise OutputError(
            f"{target}: refuses to write into an existing non-empty directory"
        )


def _checked_io_file(
    item: Any, connected: "ConnectedPlan | None", side: str
) -> tuple[str, bytes] | None:
    """The I/O file one side carries, once its name is known to be safe to write.

    The name comes from outside this module, so it is checked here: one plain
    component of the side directory, and not one of the names the side keeps
    for the model itself.
    """
    io_file = None if connected is None else item.io_file
    if io_file is None:
        return None
    io_name = io_file[0]
    if Path(io_name).name != io_name or io_name in {"", ".", ".."}:
        raise OutputError(
            f"{side}: {io_name!r} is not a safe file name for the I/O file"
        )
    if io_name in _RESERVED_SIDE_NAMES:
        raise OutputError(
            f"{side}: {io_name!r} is a name the side keeps for the model; "
            "the I/O file needs another name"
        )
    return io_file


def _write_sides(
    model: SavedModelFile,
    plan: ValidatedPlan,
    staging: Path,
    connected: "ConnectedPlan | None",
    bindings: dict | None,
    hardware: Any,
) -> dict[str, tuple[SideSummary, list[dict[str, Any]]]]:
    results: dict[str, tuple[SideSummary, list[dict[str, Any]]]] = {}
    items = plan.candidate.sides if connected is None else connected.models
    for item in items:
        side = item.id if connected is None else item.target
        _safe_side_name(side)
        io_file = _checked_io_file(item, connected, side)
        side_dir = staging / side
        side_dir.mkdir()
        if connected is None:
            data, summary = _static_side_model(model, plan, side)
        else:
            data = item.saved_model_bytes
            summary = SideSummary(
                saved_model_sha256=item.sha256,
                compute_node_count=len(plan.candidate.side_nodes(side)),
                infrastructure_node_count=len(
                    plan.candidate.shared_infrastructure_nodes
                ),
                boundary_inputs=item.boundary_inputs,
                signatures_removed=item.signatures_removed,
                collections_removed=item.collections_removed,
            )
        if connected is None:
            try:
                data, artifact = bind_saved_model(
                    data, plan, side, bindings, hardware
                )
            except DeviceBindingError as exc:
                raise OutputError(str(exc)) from exc
            summary = replace(
                summary, saved_model_sha256=hashlib.sha256(data).hexdigest()
            )
            (side_dir / _BINDING_FILENAME).write_bytes(stable_json_bytes(artifact))
        (side_dir / _MODEL_FILENAME).write_bytes(data)
        if io_file is not None:
            (side_dir / io_file[0]).write_bytes(io_file[1])
        resources = _copy_resources(Path(model.path).parent, side_dir)
        if summary.signatures_removed:
            logger.warning(
                "%s: %d SignatureDef(s) removed; see output-manifest.json",
                side,
                len(summary.signatures_removed),
            )
        if summary.collections_removed:
            logger.warning(
                "%s: %d collection(s) removed; see output-manifest.json",
                side,
                len(summary.collections_removed),
            )
        logger.debug(
            "%s: compute=%d infrastructure=%d calls=%d boundary_inputs=%d "
            "resources=%d",
            side,
            summary.compute_node_count,
            summary.infrastructure_node_count,
            0 if connected is None else len(item.call_ids),
            len(summary.boundary_inputs),
            len(resources),
        )
        results[side] = (summary, resources)
    return results


def _static_side_model(
    model: SavedModelFile, plan: ValidatedPlan, side: str
) -> tuple[bytes, SideSummary]:
    saved_model = model.copy_saved_model()
    meta = saved_model.meta_graphs[model.meta_graph_index]
    graph_def, boundary_input_map = _static_side_graph_def(
        meta.graph_def, plan, side
    )
    meta.graph_def.CopyFrom(graph_def)
    _remap_boundary_metadata(meta, boundary_input_map)
    boundary_inputs = tuple(sorted({
        _tensor_node(ref) for ref in boundary_input_map.values()
    }))
    boundary_shapes = _boundary_shapes(plan, side, set(boundary_input_map))
    compute_nodes = plan.candidate.side_nodes(side)
    present = (
        set(compute_nodes)
        | set(plan.candidate.shared_infrastructure_nodes)
        | set(boundary_inputs)
    )
    removed = _filter_signatures(meta, present, boundary_input_map)
    _remove_signature_object_graph_refs(meta, removed)
    removed_assets = _filter_asset_metadata(meta, present)
    removed_collections = tuple(sorted(set(removed_assets) | set(filter_collections(
        meta, present, check_placeholder_ports=True
    ))))
    data = saved_model.SerializeToString(deterministic=True)
    summary = _StaticSideSummary(
        saved_model_sha256=hashlib.sha256(data).hexdigest(),
        compute_node_count=len(compute_nodes),
        infrastructure_node_count=len(
            plan.candidate.shared_infrastructure_nodes
        ),
        boundary_inputs=boundary_inputs,
        signatures_removed=tuple(sorted(removed)),
        collections_removed=removed_collections,
        boundary_input_map=tuple(sorted(boundary_input_map.items())),
        boundary_input_shapes=tuple(sorted(boundary_shapes.items())),
    )
    return data, summary


def _static_side_graph_def(
    source: Any, plan: ValidatedPlan, side: str
) -> tuple[Any, dict[str, str]]:
    from tensorflow.core.framework import graph_pb2
    from tensorflow.python.framework import dtypes

    compute = frozenset(plan.candidate.side_nodes(side))
    keep = compute | frozenset(plan.candidate.shared_infrastructure_nodes)
    graph_def = graph_pb2.GraphDef()
    for node in source.node:
        if node.name in keep:
            graph_def.node.add().CopyFrom(node)
    if source.HasField("library"):
        graph_def.library.CopyFrom(source.library)
    if source.HasField("versions"):
        graph_def.versions.CopyFrom(source.versions)

    boundary_specs: dict[str, tuple[str, tuple | None]] = {}
    for edge in plan.candidate.boundary_edges:
        if edge.target_side != side or edge.source in keep:
            continue
        if edge.control:
            raise OutputError(
                f"{side}: control boundary edge {edge.source!r} -> "
                f"{edge.target!r} needs a communication plan"
            )
        if edge.dtype is None:
            raise OutputError(
                f"{side}: boundary tensor {edge.tensor!r} has no known dtype"
            )
        tensor = f"{edge.source}:{_tensor_port(edge.tensor)}"
        previous = boundary_specs.get(tensor)
        signature = (edge.dtype, edge.shape)
        if previous is not None and previous != signature:
            raise OutputError(
                f"{side}: boundary tensor {tensor!r} has conflicting dtype or shape"
            )
        boundary_specs[tensor] = signature

    # One Placeholder has one output. Preserve port zero's old name and give
    # every other boundary tensor its own collision-free node in the copy.
    reserved = {node.name for node in source.node}
    boundary_input_map = {}
    for tensor, (dtype, shape) in sorted(boundary_specs.items()):
        producer, _, port = tensor.rpartition(":")
        name = producer
        if port != "0":
            base = f"annc_boundary/{producer}/port_{port}"
            name, suffix = base, 0
            while name in reserved:
                suffix += 1
                name = f"{base}_{suffix}"
        reserved.add(name)
        node = graph_def.node.add()
        node.name = name
        node.op = "Placeholder"
        node.attr["dtype"].type = dtypes.as_dtype(dtype).as_datatype_enum
        shape_proto = node.attr["shape"].shape
        if shape is None:
            shape_proto.unknown_rank = True
        else:
            for dimension in shape:
                shape_proto.dim.add().size = -1 if dimension is None else dimension
        boundary_input_map[tensor] = f"{name}:0"

    for node in graph_def.node:
        for index, ref in enumerate(node.input):
            if not ref.startswith("^") and _tensor_port(ref) != 0:
                replacement = boundary_input_map.get(
                    f"{_tensor_node(ref)}:{_tensor_port(ref)}"
                )
                if replacement is not None:
                    node.input[index] = replacement

    names = {node.name for node in graph_def.node}
    assigned_elsewhere = {
        name for assignment in plan.candidate.sides
        if assignment.id != side for name in assignment.nodes
    }
    for node in graph_def.node:
        # Cross-partition colocation was checked against the declared physical
        # device. A reference to a node in another exported graph cannot be
        # resolved by TensorFlow's local importer. Preserve local constraints.
        classes = node.attr.get("_class")
        if classes is not None:
            retained = [
                value for value in classes.list.s
                if not value.startswith(b"loc:@")
                or value[5:].decode("utf-8", errors="replace") in names
                or value[5:].decode("utf-8", errors="replace")
                not in assigned_elsewhere
            ]
            if len(retained) != len(classes.list.s):
                del classes.list.s[:]
                classes.list.s.extend(retained)
                if not retained:
                    del node.attr["_class"]
        for ref in node.input:
            base = ref.lstrip("^").rsplit(":", 1)[0]
            if base not in names:
                raise OutputError(
                    f"{side}: node {node.name!r} references unresolved input "
                    f"{ref!r}"
                )
    return graph_def, boundary_input_map


def _remap_boundary_metadata(meta: Any, mapping: dict[str, str]) -> None:
    """Keep tensor references consistent with nonzero-port placeholders."""
    def remap(ref):
        if ref.startswith("^") or _tensor_port(ref) == 0:
            return ref
        return mapping.get(f"{_tensor_node(ref)}:{_tensor_port(ref)}", ref)

    for signature in meta.signature_def.values():
        for info in (*signature.inputs.values(), *signature.outputs.values()):
            if info.WhichOneof("encoding") == "name":
                info.name = remap(info.name)
            elif info.WhichOneof("encoding") == "coo_sparse":
                sparse = info.coo_sparse
                sparse.values_tensor_name = remap(sparse.values_tensor_name)
                sparse.indices_tensor_name = remap(sparse.indices_tensor_name)
                sparse.dense_shape_tensor_name = remap(sparse.dense_shape_tensor_name)
    for collection in meta.collection_def.values():
        for index, ref in enumerate(collection.node_list.value):
            collection.node_list.value[index] = remap(ref)
    for asset in meta.asset_file_def:
        if asset.tensor_info.WhichOneof("encoding") == "name":
            asset.tensor_info.name = remap(asset.tensor_info.name)
    collection = meta.collection_def.get("saved_model_assets")
    if collection is not None:
        from tensorflow.core.protobuf import meta_graph_pb2

        for packed in collection.any_list.value:
            asset = meta_graph_pb2.AssetFileDef()
            if packed.Unpack(asset) and asset.tensor_info.WhichOneof("encoding") == "name":
                asset.tensor_info.name = remap(asset.tensor_info.name)
                packed.Pack(asset)


def _filter_signatures(
    meta: Any, present: set[str], boundary_input_map: dict[str, str] | None = None
) -> list[str]:
    placeholders = {
        node.name for node in meta.graph_def.node
        if node.op in {"Placeholder", "PlaceholderWithDefault"}
    }
    removed: list[str] = []
    for key in list(meta.signature_def):
        signature = meta.signature_def[key]
        tensors = list(signature.inputs.values()) + list(
            signature.outputs.values()
        )
        references = []
        for info in tensors:
            if info.WhichOneof("encoding") == "coo_sparse":
                sparse = info.coo_sparse
                references.extend((
                    sparse.values_tensor_name, sparse.indices_tensor_name,
                    sparse.dense_shape_tensor_name,
                ))
            else:
                references.append(info.name)
        if all(_reference_present(ref, present, placeholders) for ref in references):
            _add_boundary_signature_inputs(signature, meta, boundary_input_map or {})
            continue
        removed.append(key)
        del meta.signature_def[key]
    return removed


def _add_boundary_signature_inputs(
    signature: Any, meta: Any, boundary_input_map: dict[str, str]
) -> None:
    """Expose the local Placeholder inputs needed to execute this signature."""
    nodes = {node.name: node for node in meta.graph_def.node}
    existing_names = {info.name for info in signature.inputs.values()}
    required_nodes = _signature_output_dependencies(signature, nodes)
    for index, (_, ref) in enumerate(sorted(boundary_input_map.items())):
        if ref in existing_names:
            continue
        node_name = _tensor_node(ref)
        if node_name not in required_nodes:
            continue
        node = nodes.get(node_name)
        if node is None:
            continue
        key = f"annc_boundary_{index}"
        suffix = 0
        while key in signature.inputs:
            suffix += 1
            key = f"annc_boundary_{index}_{suffix}"
        info = signature.inputs[key]
        info.name = ref
        info.dtype = node.attr["dtype"].type
        if "shape" in node.attr:
            info.tensor_shape.CopyFrom(node.attr["shape"].shape)
        existing_names.add(ref)


def _signature_output_dependencies(signature: Any, nodes: dict[str, Any]) -> set[str]:
    """Return graph nodes on data/control paths to this signature's outputs."""
    pending = []
    for info in signature.outputs.values():
        if info.WhichOneof("encoding") == "coo_sparse":
            pending.extend((
                info.coo_sparse.values_tensor_name,
                info.coo_sparse.indices_tensor_name,
                info.coo_sparse.dense_shape_tensor_name,
            ))
        elif info.WhichOneof("encoding") == "name":
            pending.append(info.name)
    dependencies = set()
    while pending:
        name = _tensor_node(pending.pop())
        if name in dependencies or name not in nodes:
            continue
        dependencies.add(name)
        pending.extend(nodes[name].input)
    return dependencies


def _remove_signature_object_graph_refs(meta: Any, removed: list[str]) -> None:
    """Keep the TF2 trackable signature map in sync with retained SignatureDefs."""
    if not removed or not meta.HasField("object_graph_def"):
        return
    removed = set(removed)
    graph = meta.object_graph_def
    for node in graph.nodes:
        if not node.HasField("user_object") or node.user_object.identifier != "signature_map":
            continue
        children = [child for child in node.children if child.local_name not in removed]
        dependencies = [item for item in node.dependencies if item.local_name not in removed]
        del node.children[:]
        node.children.extend(children)
        del node.dependencies[:]
        node.dependencies.extend(dependencies)


def _filter_asset_metadata(meta: Any, present: set[str]) -> tuple[str, ...]:
    """Drop asset declarations whose filepath tensor is absent from this side."""
    from tensorflow.core.protobuf import meta_graph_pb2

    placeholders = {
        node.name for node in meta.graph_def.node
        if node.op in {"Placeholder", "PlaceholderWithDefault"}
    }
    kept_assets = []
    for asset in meta.asset_file_def:
        if _reference_present(asset.tensor_info.name, present, placeholders):
            kept_assets.append(asset)
    del meta.asset_file_def[:]
    meta.asset_file_def.extend(kept_assets)

    removed = []
    collection = meta.collection_def.get("saved_model_assets")
    if collection is not None:
        kept = []
        for packed in collection.any_list.value:
            asset = meta_graph_pb2.AssetFileDef()
            if packed.Unpack(asset):
                if _reference_present(asset.tensor_info.name, present, placeholders):
                    kept.append(packed)
            else:
                kept.append(packed)
        del collection.any_list.value[:]
        collection.any_list.value.extend(kept)
        if not kept:
            del meta.collection_def["saved_model_assets"]
            removed.append("saved_model_assets")

    collection = meta.collection_def.get("asset_filepaths")
    if collection is not None:
        before = len(collection.node_list.value)
        kept = [
            ref for ref in collection.node_list.value
            if _reference_present(ref, present, placeholders)
        ]
        del collection.node_list.value[:]
        collection.node_list.value.extend(kept)
        if not kept and before:
            del meta.collection_def["asset_filepaths"]
            removed.append("asset_filepaths")
    return tuple(sorted(removed))


def _boundary_shapes(
    plan: ValidatedPlan, side: str, boundary_tensors: set[str]
) -> dict[str, tuple | None]:
    shapes = {}
    for edge in plan.candidate.boundary_edges:
        if edge.target_side != side or edge.control:
            continue
        tensor = f"{edge.source}:{_tensor_port(edge.tensor)}"
        if tensor not in boundary_tensors:
            continue
        previous = shapes.get(tensor)
        if previous is not None and previous != edge.shape:
            raise OutputError(f"{side}: boundary tensor {tensor!r} has conflicting shapes")
        shapes[tensor] = edge.shape
    return shapes


def _copy_resources(source_dir: Path, side_dir: Path) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    for name in _RESOURCE_DIRS:
        source = source_dir / name
        if not source.exists():
            continue
        if not source.is_dir():
            raise OutputError(
                f"{source}: expected a directory for SavedModel resources"
            )
        destination = side_dir / name
        shutil.copytree(source, destination)
        for path in sorted(destination.rglob("*")):
            if not path.is_file():
                continue
            # Hash in place: a checkpoint shard may be far larger than memory.
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            copied.append(
                {
                    "path": str(path.relative_to(side_dir)),
                    "size_bytes": path.stat().st_size,
                    "sha256": digest,
                }
            )
    return copied
