"""GraphPartitioner: unified spec sources, resolution, validation, evaluation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import (
    PartitionResolveError,
    PartitionSpecError,
    PartitionValidationError,
    stable_json_bytes,
)
from annc_partition.reader.graph import (
    GraphView,
    control_flow_regions,
    scope_index,
    shared_infrastructure_nodes,
)
from annc_partition.reader.interface import (
    ResolvedInterface,
    interface_from_fetches,
    resolve_explicit_interface,
)
from annc_partition.reader.reader import SavedModelFile
from annc_partition.reader.tensors import node_defs, observed_dtype, observed_shape, tensor_port
from annc_partition.partition.finerank import PlanningGraphs, extract_finerank, finerank_pruning_inputs
from annc_partition.partition.prune import prune_dead_nodes
from annc_partition.partition.placement import resolve_device_placement
from annc_partition.partition.sketch import SketchHeuristic
from annc_partition.partition.spec import (
    DeviceGroupSpec,
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
    load_partition_spec,
)
from annc_partition.validate.validator import PartitionValidator, ValidationReport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BoundaryEdge:
    """One crossing edge recomputed from the original graph dependencies."""

    tensor: str
    source: str
    target: str
    source_side: str
    target_side: str
    index: int
    control: bool
    dtype: str | None
    shape: tuple | None
    evidence: str  # observed | unknown

    def key(self) -> tuple[str, str, str, int, bool]:
        return (self.source, self.target, self.tensor, self.index, self.control)


@dataclass(frozen=True)
class SideAssignment:
    """Complete node set assigned to one declared target."""

    id: str
    nodes: tuple[str, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {"id": self.id, "nodes": list(self.nodes), "node_count": len(self.nodes)}


@dataclass(frozen=True)
class StaticMetrics:
    """Deterministic static facts about one candidate; no execution claims."""

    boundary_tensor_count: int
    boundary_edge_count: int
    known_boundary_bytes: int
    unknown_shape_count: int
    side_node_counts: tuple[tuple[str, int], ...] = ()
    shared_infrastructure_node_count: int = 0

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "boundary_tensor_count": self.boundary_tensor_count,
            "boundary_edge_count": self.boundary_edge_count,
            "known_boundary_bytes": self.known_boundary_bytes,
            "unknown_shape_count": self.unknown_shape_count,
            "side_node_counts": dict(self.side_node_counts),
            "shared_infrastructure_node_count": self.shared_infrastructure_node_count,
        }


@dataclass(frozen=True)
class CutCandidate:
    """Complete, non-overlapping assignment; never carries validity claims."""

    spec: PartitionSpec
    sides: tuple[SideAssignment, ...]
    boundary_edges: tuple[BoundaryEdge, ...]
    expansion_notes: tuple[str, ...]
    metrics: StaticMetrics
    shared_infrastructure_nodes: tuple[str, ...] = ()
    target_machines: tuple[tuple[str, str], ...] = ()
    node_devices: tuple[tuple[str, str], ...] = ()

    @property
    def host(self) -> str:
        return self.spec.host

    def side_nodes(self, target_id: str) -> tuple[str, ...]:
        for side in self.sides:
            if side.id == target_id:
                return side.nodes
        return ()


@dataclass(frozen=True)
class ValidatedPlan:
    """Candidate plus independent validation; exists only without errors."""

    candidate: CutCandidate
    report: ValidationReport
    graph_sha256: str
    tags: tuple[str, ...]
    model: SavedModelFile | None = field(default=None, compare=False, repr=False)
    pruned_nodes: tuple[str, ...] = field(default=(), compare=False, repr=False)
    resolved_interface: ResolvedInterface | None = field(
        default=None, compare=False, repr=False
    )
    #: Contracts the plan was typed with; later stages reuse them.
    custom_ops: Any = field(default=None, compare=False, repr=False)
    hardware: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.report.errors:
            raise AssertionError(
                "ValidatedPlan cannot exist with validation errors"
            )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "graph_sha256": self.graph_sha256,
            "tags": list(self.tags),
            "host": self.candidate.host,
            "sides": [side.to_json_dict() for side in self.candidate.sides],
            "target_machines": dict(self.candidate.target_machines),
            "node_devices": dict(self.candidate.node_devices),
            "metrics": self.candidate.metrics.to_json_dict(),
            "shared_infrastructure_nodes": list(
                self.candidate.shared_infrastructure_nodes
            ),
            "boundary_edges": [
                {
                    "tensor": edge.tensor,
                    "source": edge.source,
                    "target": edge.target,
                    "source_side": edge.source_side,
                    "target_side": edge.target_side,
                    "control": edge.control,
                    "dtype": edge.dtype,
                    "shape": list(edge.shape) if edge.shape is not None else None,
                    "evidence": edge.evidence,
                }
                for edge in self.candidate.boundary_edges
            ],
            "expansion_notes": list(self.candidate.expansion_notes),
            "report": self.report.to_json_dict(),
            "deployable": False,
        }

    def serialize(self) -> bytes:
        return stable_json_bytes(self.to_json_dict())


@dataclass(frozen=True)
class PartitionPlan:
    """Resolved candidate and optional bound model before validation."""

    candidate: CutCandidate
    view: GraphView = field(compare=False, repr=False)
    graph_sha256: str = ""
    tags: tuple[str, ...] = ()
    model: SavedModelFile | None = field(default=None, compare=False, repr=False)
    pruned_nodes: tuple[str, ...] = field(default=(), compare=False, repr=False)
    resolved_interface: ResolvedInterface | None = field(
        default=None, compare=False, repr=False
    )
    custom_ops: Any = field(default=None, compare=False, repr=False)
    hardware: Any = field(default=None, compare=False, repr=False)

    def validated(self, report: ValidationReport) -> ValidatedPlan:
        """Bind one validation report and return the downstream plan."""
        return ValidatedPlan(
            candidate=self.candidate,
            report=report,
            graph_sha256=self.graph_sha256,
            tags=self.tags,
            model=self.model,
            pruned_nodes=self.pruned_nodes,
            resolved_interface=self.resolved_interface,
            custom_ops=self.custom_ops,
            hardware=self.hardware,
        )


ResolvedCandidate = PartitionPlan


def _normalise_hardware(hardware: Any) -> Any:
    """Load rich Hardware v1 from a path or decoded JSON payload."""
    if isinstance(hardware, (str, Path)):
        from annc_partition.hardware import Hardware

        return Hardware.load(hardware)
    if isinstance(hardware, dict):
        from annc_partition.hardware import Hardware

        return Hardware.from_payload(hardware)
    return hardware


class PartitionSpecResolver:
    """One model context; resolve() is deterministic per spec."""

    def __init__(
        self,
        model: SavedModelFile,
        hardware: Any,
        *,
        custom_ops: Any = None,
    ) -> None:
        self.model = model
        self.hardware = _normalise_hardware(hardware)
        self.view = GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
        self.node_defs = node_defs(model.graph_def)
        self._scopes = scope_index(self.view)

    def resolve(self, spec: PartitionSpec) -> CutCandidate:
        self._verify_identity(spec)
        infrastructure = shared_infrastructure_nodes(
            self.view, self.model.meta_graph, spec.init_collections()
        )
        third = frozenset(infrastructure)
        sides, target_machines, node_devices, notes = resolve_device_placement(
            self.view, spec, self.hardware, third
        )

        side_of = {
            name: target_id
            for target_id, members in sides.items()
            for name in members
        }
        boundary = self._boundary_edges(side_of, third)
        return CutCandidate(
            spec=spec,
            sides=tuple(
                SideAssignment(id=target_id, nodes=tuple(sorted(sides[target_id])))
                for target_id in sorted(sides)
            ),
            boundary_edges=boundary,
            expansion_notes=notes,
            metrics=self._metrics(sides, boundary, infrastructure),
            shared_infrastructure_nodes=tuple(sorted(infrastructure)),
            target_machines=target_machines,
            node_devices=node_devices,
        )

    def _verify_identity(self, spec: PartitionSpec) -> None:
        if spec.graph_sha256 != self.model.sha256:
            raise PartitionSpecError(
                "model.graph_sha256 does not match the input model: "
                f"spec {spec.graph_sha256} != model {self.model.sha256}"
            )
        if spec.tags is None:
            if self.model.meta_graph_count != 1:
                raise PartitionSpecError(
                    "model.tags must be given: the input model has "
                    f"{self.model.meta_graph_count} MetaGraphs"
                )
        elif frozenset(spec.tags) != frozenset(self.model.tags):
            raise PartitionSpecError(
                f"model.tags {sorted(spec.tags)} do not match the selected "
                f"MetaGraph tags {sorted(self.model.tags)}"
            )

    def _boundary_edges(
        self,
        side_of: dict[str, str],
        third: frozenset[str],
    ) -> tuple[BoundaryEdge, ...]:
        edges: list[BoundaryEdge] = []
        for edge in self.view.edges:
            if edge.source in third or edge.target in third:
                continue
            source_side = side_of[edge.source]
            target_side = side_of[edge.target]
            if source_side == target_side:
                continue
            if edge.control:
                dtype, shape = None, None
            else:
                dtype, shape = self._tensor_signature(edge.source, edge.tensor)
            edges.append(
                BoundaryEdge(
                    tensor=edge.tensor,
                    source=edge.source,
                    target=edge.target,
                    source_side=source_side,
                    target_side=target_side,
                    index=edge.index,
                    control=edge.control,
                    dtype=dtype,
                    shape=shape,
                    evidence="observed" if dtype is not None else "unknown",
                )
            )
        return tuple(sorted(edges, key=lambda item: item.key()))

    def _tensor_signature(
        self, source_name: str, tensor: str
    ) -> tuple[str | None, tuple | None]:
        """The reader's dtype and shape: the edge states what the plan transfers."""
        node = self.view.node(source_name)
        if node is None:
            return None, None
        node_def = self.node_defs.get(source_name)
        port = tensor_port(tensor)
        return observed_dtype(node, node_def, port), observed_shape(node, node_def, port)

    def _metrics(
        self,
        sides: dict[str, set[str]],
        boundary: tuple[BoundaryEdge, ...],
        infrastructure: frozenset[str],
    ) -> StaticMetrics:
        data_edges = [edge for edge in boundary if not edge.control]
        tensors = {edge.tensor for edge in data_edges}
        known_bytes = 0
        unknown = 0
        for tensor in sorted(tensors):
            edge = next(item for item in data_edges if item.tensor == tensor)
            size = _dtype_size(edge.dtype)
            dims = edge.shape
            if size is None or dims is None or any(
                not isinstance(dim, int) or dim < 0 for dim in dims
            ):
                unknown += 1
                continue
            count = 1
            for dim in dims:
                count *= dim
            known_bytes += size * count
        return StaticMetrics(
            boundary_tensor_count=len(tensors),
            boundary_edge_count=len(boundary),
            known_boundary_bytes=known_bytes,
            unknown_shape_count=unknown,
            side_node_counts=tuple(
                (target_id, len(sides[target_id])) for target_id in sorted(sides)
            ),
            shared_infrastructure_node_count=len(infrastructure),
        )


def _dtype_size(dtype: str | None) -> int | None:
    if dtype is None:
        return None
    try:
        from tensorflow.python.framework import dtypes

        size = dtypes.as_dtype(dtype).size
    except (ImportError, TypeError, KeyError):
        return None
    return size or None


class Heuristic(Protocol):
    """A deterministic PartitionSpec source; validation stays downstream."""

    id: str

    def propose(self, model: SavedModelFile) -> PartitionSpec: ...


def _spec_for(
    model: SavedModelFile,
    heuristic_id: str,
    parameters: dict,
    units: list[PartitionUnitSpec],
    hardware: Any,
    *,
    custom_ops: Any = None,
) -> PartitionSpec:
    hardware = _normalise_hardware(hardware)
    if hardware is None:
        raise PartitionSpecError(f"{heuristic_id} scope selection requires rich Hardware v1")
    devices = {device.id: device for device in hardware.devices}
    host_device = devices[hardware.host]
    accelerators = [device for device in hardware.devices if device.type == "gpu"]
    if len(accelerators) != 1:
        raise PartitionSpecError(
            f"{heuristic_id} scope selection requires exactly one GPU in rich Hardware v1"
        )
    accelerator = accelerators[0]
    selected = tuple(sorted(units, key=lambda unit: unit.key()))
    view = GraphView.from_graph_def(
        model.graph_def, label=model.path, custom_ops=custom_ops
    )
    infrastructure = shared_infrastructure_nodes(
        view, model.meta_graph, default_init_collections()
    )
    compute = frozenset(view.nodes) - infrastructure
    scopes = scope_index(view)
    accelerator_nodes = set()
    for unit in selected:
        if unit.kind == "node":
            if unit.id not in compute:
                raise PartitionSpecError(f"{heuristic_id}: unknown node {unit.id!r}")
            accelerator_nodes.add(unit.id)
        else:
            members = scopes.get(unit.id)
            if not members:
                raise PartitionSpecError(f"{heuristic_id}: unknown or empty scope {unit.id!r}")
            accelerator_nodes.update(set(members) & compute)
    accelerator_nodes.intersection_update(compute)
    region_nodes = set(accelerator_nodes)
    for region in control_flow_regions(view):
        if accelerator_nodes.intersection(region):
            region_nodes.update(set(region) & compute)
    host_units = tuple(
        PartitionUnitSpec("node", name)
        for name in sorted(compute - region_nodes)
    )
    same_machine = host_device.machine_id == accelerator.machine_id
    host_groups = [DeviceGroupSpec(host_device.id, host_units)]
    accelerator_groups = [DeviceGroupSpec(accelerator.id, selected)]
    targets = [
        TargetSpec("cpu", host_device.machine_id, tuple(host_groups)),
    ]
    if same_machine:
        targets[0] = TargetSpec(
            "cpu",
            host_device.machine_id,
            (DeviceGroupSpec(host_device.id, host_units),
             DeviceGroupSpec(accelerator.id, selected)),
        )
    else:
        targets.append(TargetSpec("gpu", accelerator.machine_id, tuple(accelerator_groups)))
    return PartitionSpec(
        graph_sha256=model.sha256,
        targets=tuple(targets),
        host="cpu",
        tags=tuple(sorted(model.tags)) if model.tags else None,
        infrastructure_init_collections=default_init_collections(),
        origin=tuple(
            sorted(
                {"kind": "heuristic", "id": heuristic_id, "parameters": parameters}.items()
            )
        ),
    )


class ScopeHeuristic:
    """Generate an automatic scope plan, or select an explicit scope."""

    id = "scope"

    def __init__(self, scope: str | None = None, *, hardware=None, op_affinity=None) -> None:
        self.scope = scope
        self.hardware = _normalise_hardware(hardware)
        self.op_affinity = op_affinity

    def propose(
        self, model: SavedModelFile, *, hardware: Any = None, custom_ops: Any = None,
        interface: Any = None,
    ) -> PartitionSpec:
        hardware = _normalise_hardware(hardware) or self.hardware
        if self.scope is None:
            from annc_partition.partition.scope import OpAffinity, generate_scope_spec

            if hardware is None:
                raise PartitionSpecError("scope planning requires explicit rich Hardware v1")
            policy = self.op_affinity
            if not isinstance(policy, OpAffinity):
                policy = OpAffinity.load(policy)
            return generate_scope_spec(
                model, hardware, policy, custom_ops=custom_ops, interface=interface
            )
        resolver = PartitionSpecResolver(
            model, hardware, custom_ops=custom_ops
        )
        members = resolver._scopes.get(self.scope)
        if not members:
            raise PartitionSpecError(
                f"ScopeHeuristic: unknown or empty scope {self.scope!r}"
            )
        return _spec_for(
            model,
            self.id,
            {"scope": self.scope},
            [PartitionUnitSpec(kind="scope", id=self.scope)],
            hardware,
            custom_ops=custom_ops,
        )


BUILTIN_HEURISTICS = {
    "scope": ScopeHeuristic,
    "sketch": SketchHeuristic,
    "sketch-v2": lambda: SketchHeuristic("v2"),
}


@dataclass(frozen=True)
class HeuristicResult:
    """One evaluate() outcome: candidate or failure, never silently dropped."""

    heuristic_id: str
    spec: PartitionSpec | None
    candidate: CutCandidate | None
    plan: ValidatedPlan | None
    report: ValidationReport | None
    error: str | None

    @property
    def metrics(self) -> StaticMetrics | None:
        return self.candidate.metrics if self.candidate is not None else None


class GraphPartitioner:
    """Resolve one plan, optionally validate it, or batch-evaluate sources."""

    def __init__(self, *, hardware: Any = None) -> None:
        self.hardware = _normalise_hardware(hardware)

    def resolve(
        self,
        model: SavedModelFile,
        *,
        config_path: str | Path | PartitionSpec | None = None,
        heuristic: Heuristic | str | None = None,
        prune_dead: bool = False,
        custom_ops: Any = None,
        skip_finerank_filter: bool = False,
    ) -> ResolvedCandidate:
        """Resolve one candidate source; validity is never claimed here."""
        return self.plan(
            model,
            config_path=config_path,
            heuristic=heuristic,
            prune_dead=prune_dead,
            custom_ops=custom_ops,
            skip_finerank_filter=skip_finerank_filter,
        )

    def validate(
        self, model: SavedModelFile, resolved: ResolvedCandidate
    ) -> ValidatedPlan:
        """Independently validate one resolved candidate; errors raise."""
        bound_model = resolved.model or model
        report = PartitionValidator().validate(
            resolved.candidate,
            resolved.view,
            bound_model.graph_def,
            bound_model.meta_graph,
            hardware=self.hardware or resolved.hardware,
        )
        if report.errors:
            raise PartitionValidationError(report)
        return ValidatedPlan(
            candidate=resolved.candidate,
            report=report,
            graph_sha256=resolved.graph_sha256 or model.sha256,
            tags=resolved.tags or model.tags,
            model=bound_model,
            pruned_nodes=resolved.pruned_nodes,
            resolved_interface=resolved.resolved_interface,
            custom_ops=resolved.custom_ops,
            hardware=self.hardware or resolved.hardware,
        )

    def plan(
        self,
        model: SavedModelFile,
        *,
        config_path: str | Path | PartitionSpec | None = None,
        heuristic: Heuristic | str | None = None,
        prune_dead: bool = False,
        custom_ops: Any = None,
        fetches: tuple[str, ...] = (),
        skip_finerank_filter: bool = False,
    ) -> PartitionPlan:
        """Resolve exactly one candidate source without independent validation.

        ``prune_dead`` removes SignatureDef-unreachable nodes before planning.
        The CLI always enables it for connected output; library callers can
        still resolve unpruned candidates for inspection and future extensions.
        ``config_path`` also accepts an already validated in-memory PartitionSpec;
        its model identity is checked by the same resolver as a file-based spec.
        ``custom_ops`` describes ops TensorFlow does not register.
        ``skip_finerank_filter`` bypasses branch selection without disabling pruning.
        """
        if (config_path is None) == (heuristic is None):
            raise PartitionSpecError(
                "exactly one of config_path or heuristic must be provided"
            )
        if isinstance(config_path, PartitionSpec):
            manual = config_path
        elif config_path is not None:
            manual = load_partition_spec(config_path)
        else:
            manual = None
        strategy = None if manual is not None else self._heuristic(heuristic)
        hardware = self.hardware or _normalise_hardware(
            getattr(strategy, "hardware", None)
        )
        if hardware is None:
            raise PartitionSpecError(
                "partition planning requires explicit rich Hardware v1"
            )
        if prune_dead and not skip_finerank_filter and isinstance(strategy, (SketchHeuristic, ScopeHeuristic)):
            model, fetches = finerank_pruning_inputs(model, fetches, custom_ops=custom_ops)
        declaration = manual
        if fetches:
            if manual is not None and manual.interface is not None:
                raise PartitionSpecError("--fetch conflicts with an existing model.interface declaration")
            generated = interface_from_fetches(model, fetches, custom_ops=custom_ops)
            if manual is not None:
                manual = replace(manual, interface=generated)
                declaration = manual
            else:
                declaration = PartitionSpec(model.sha256, interface=generated)
        interface = declaration.interface if declaration is not None else None
        resolved_interface = (
            resolve_explicit_interface(model, interface, custom_ops=custom_ops)
            if interface is not None
            else None
        )
        pruned_model, pruned_nodes = model, ()
        if prune_dead:
            pruned_model, pruned_nodes = prune_dead_nodes(
                model, declaration, resolved_interface=resolved_interface
            )
        if skip_finerank_filter:
            planning = PlanningGraphs.unfiltered(pruned_model, interface)
        else:
            planning = extract_finerank(pruned_model, manual, interface=interface, custom_ops=custom_ops)
        if manual is not None:
            spec = manual
        else:
            if isinstance(strategy, (SketchHeuristic, ScopeHeuristic)):
                spec = strategy.propose(
                    planning.snapshot,
                    interface=planning.planning_interface,
                    hardware=hardware,
                    custom_ops=custom_ops,
                )
            else:
                spec = strategy.propose(planning.snapshot)
            spec = planning.restore_interface(spec)
            if interface is None and spec.interface is not None:
                resolved_interface = resolve_explicit_interface(
                    pruned_model, spec.interface, custom_ops=custom_ops
                )
        resolver = PartitionSpecResolver(
            pruned_model, hardware, custom_ops=custom_ops
        )
        candidate = planning.resolve(resolver, spec, custom_ops=custom_ops)
        side_summary = ",".join(
            f"{side.id}:{len(side.nodes)}" for side in candidate.sides
        )
        logger.debug(
            "candidate: sides=%s boundary_tensors=%d",
            side_summary,
            candidate.metrics.boundary_tensor_count,
        )
        plan = PartitionPlan(
            candidate=candidate,
            graph_sha256=model.sha256,
            tags=model.tags,
            model=pruned_model,
            view=resolver.view,
            pruned_nodes=pruned_nodes,
            resolved_interface=resolved_interface,
            custom_ops=custom_ops,
            hardware=hardware,
        )
        _log_plan(plan)
        return plan

    def design(
        self,
        model: SavedModelFile,
        *,
        config_path: str | Path | PartitionSpec | None = None,
        heuristic: Heuristic | str | None = None,
        prune_dead: bool = False,
        custom_ops: Any = None,
        skip_finerank_filter: bool = False,
    ) -> ValidatedPlan:
        """Resolve one candidate source and run independent validation."""
        plan = self.plan(
            model,
            config_path=config_path,
            heuristic=heuristic,
            prune_dead=prune_dead,
            custom_ops=custom_ops,
            skip_finerank_filter=skip_finerank_filter,
        )
        report = PartitionValidator().validate(
            plan.candidate,
            plan.view,
            plan.model.graph_def,
            plan.model.meta_graph,
            hardware=plan.hardware,
        )
        if report.errors:
            raise PartitionValidationError(report)
        return plan.validated(report)

    def evaluate(
        self,
        model: SavedModelFile,
        *,
        heuristics: list[Heuristic],
        prune_dead: bool = False,
        custom_ops: Any = None,
        skip_finerank_filter: bool = False,
    ) -> tuple[HeuristicResult, ...]:
        """Run several sources through the same resolve+validate path."""
        validator = PartitionValidator()
        results: list[HeuristicResult] = []
        prepared = {}
        for heuristic in heuristics:
            try:
                builtin = isinstance(heuristic, (SketchHeuristic, ScopeHeuristic))
                finerank = builtin and prune_dead and not skip_finerank_filter
                if finerank not in prepared:
                    source, fetches = model, ()
                    if finerank:
                        source, fetches = finerank_pruning_inputs(model, (), custom_ops=custom_ops)
                    interface = resolved = None
                    if fetches:
                        interface = interface_from_fetches(source, fetches, custom_ops=custom_ops)
                        resolved = resolve_explicit_interface(source, interface, custom_ops=custom_ops)
                        pruned_model, pruned_nodes = prune_dead_nodes(
                            source, PartitionSpec(source.sha256, interface=interface), resolved_interface=resolved
                        )
                    else:
                        pruned_model, pruned_nodes = prune_dead_nodes(source) if prune_dead else (source, ())
                    if skip_finerank_filter:
                        planning = PlanningGraphs.unfiltered(pruned_model)
                    else:
                        planning = extract_finerank(pruned_model, interface=interface, custom_ops=custom_ops)
                    prepared[finerank] = planning, pruned_nodes, resolved
                planning, pruned_nodes, resolved = prepared[finerank]
                pruned_model = planning.active
                strategy_hardware = self.hardware or _normalise_hardware(
                    getattr(heuristic, "hardware", None)
                )
                if builtin:
                    spec = heuristic.propose(
                        planning.snapshot,
                        interface=planning.planning_interface,
                        hardware=strategy_hardware,
                        custom_ops=custom_ops,
                    )
                else:
                    spec = heuristic.propose(planning.snapshot)
                spec = planning.restore_interface(spec)
            except (PartitionSpecError, PartitionResolveError) as exc:
                results.append(
                    HeuristicResult(
                        heuristic_id=heuristic.id,
                        spec=None,
                        candidate=None,
                        plan=None,
                        report=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            try:
                resolved_interface = (
                    resolved or resolve_explicit_interface(
                        pruned_model, spec.interface, custom_ops=custom_ops
                    )
                    if spec.interface is not None
                    else None
                )
                hardware = strategy_hardware
                if hardware is None:
                    raise PartitionSpecError(
                        "partition planning requires explicit rich Hardware v1"
                    )
                resolver = PartitionSpecResolver(
                    pruned_model, hardware, custom_ops=custom_ops
                )
                candidate = planning.resolve(resolver, spec, custom_ops=custom_ops)
                spec = candidate.spec
            except (PartitionSpecError, PartitionResolveError) as exc:
                results.append(
                    HeuristicResult(
                        heuristic_id=heuristic.id,
                        spec=spec,
                        candidate=None,
                        plan=None,
                        report=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            report = validator.validate(
                candidate,
                resolver.view,
                pruned_model.graph_def,
                pruned_model.meta_graph,
                hardware=hardware,
            )
            if report.errors:
                results.append(
                    HeuristicResult(
                        heuristic_id=heuristic.id,
                        spec=spec,
                        candidate=candidate,
                        plan=None,
                        report=report,
                        error="PartitionValidationError",
                    )
                )
                continue
            results.append(
                HeuristicResult(
                    heuristic_id=heuristic.id,
                    spec=spec,
                    candidate=candidate,
                    plan=ValidatedPlan(
                        candidate=candidate,
                        report=report,
                        graph_sha256=model.sha256,
                        tags=model.tags,
                        model=pruned_model,
                        pruned_nodes=pruned_nodes,
                        resolved_interface=resolved_interface,
                        custom_ops=custom_ops,
                        hardware=hardware,
                    ),
                    report=report,
                    error=None,
                )
            )
        return tuple(results)

    def _heuristic(self, heuristic: Heuristic | str) -> Heuristic:
        if not isinstance(heuristic, str):
            return heuristic
        factory = BUILTIN_HEURISTICS.get(heuristic)
        if factory is None:
            raise PartitionSpecError(
                f"unknown heuristic id {heuristic!r}; built-in ids: "
                f"{sorted(BUILTIN_HEURISTICS)}"
            )
        if heuristic == "scope":
            return ScopeHeuristic(hardware=self.hardware)  # type: ignore[return-value]
        return factory()  # type: ignore[return-value]


def _log_plan(plan: PartitionPlan) -> None:
    metrics = plan.candidate.metrics
    side_counts = ",".join(
        f"{target_id}:{count}"
        for target_id, count in metrics.side_node_counts
    )
    logger.info(
        "plan: sides=%s host=%s boundary_tensors=%d boundary_edges=%d "
        "known_bytes=%d unknown_shapes=%d",
        side_counts,
        plan.candidate.host,
        metrics.boundary_tensor_count,
        metrics.boundary_edge_count,
        metrics.known_boundary_bytes,
        metrics.unknown_shape_count,
    )
