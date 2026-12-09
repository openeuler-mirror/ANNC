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
from annc_partition.partition.prune import prune_dead_nodes
from annc_partition.partition.sketch import SketchHeuristic
from annc_partition.partition.spec import (
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
    load_partition_spec,
    validate_target_id,
)
from annc_partition.validate.validator import PartitionValidator, ValidationReport

_DTYPE_ATTRS = ("T", "dtype", "out_type")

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
        )


ResolvedCandidate = PartitionPlan


def _unit_rank(unit: PartitionUnitSpec) -> tuple[int, int]:
    """Specificity: node units outrank scope units; deeper scopes outrank."""
    if unit.kind == "node":
        return (2, 0)
    return (1, unit.id.count("/") + 1)


class PartitionSpecResolver:
    """One model context; resolve() is deterministic per spec."""

    def __init__(
        self, model: SavedModelFile, *, custom_ops: Any = None
    ) -> None:
        self.model = model
        self.view = GraphView.from_graph_def(
            model.graph_def, label=model.path, custom_ops=custom_ops
        )
        self.node_defs = {node.name: node for node in model.graph_def.node}
        self._scopes = scope_index(self.view)
        self._regions = control_flow_regions(self.view)
        self._region_index = {
            name: region for region in self._regions for name in region
        }

    def resolve(self, spec: PartitionSpec) -> CutCandidate:
        self._verify_identity(spec)
        target_units = self._target_units(spec)
        infrastructure = shared_infrastructure_nodes(
            self.view, self.model.meta_graph, spec.init_collections()
        )
        third = frozenset(infrastructure)
        compute = frozenset(self.view.nodes) - third

        expanded = {
            target_id: self._expand_units(units, target_id, third)
            for target_id, units in target_units.items()
        }

        notes: list[str] = []
        sides = {target_id: set() for target_id in target_units}
        self._resolve_claims(expanded, compute, sides, notes)
        self._extend_atomic_regions(sides, compute, notes)
        self._fill_unassigned(spec, sides, compute, notes)
        self._check_sides(spec, sides)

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
            expansion_notes=tuple(sorted(notes)),
            metrics=self._metrics(sides, boundary, infrastructure),
            shared_infrastructure_nodes=tuple(sorted(infrastructure)),
        )

    def _target_units(
        self, spec: PartitionSpec
    ) -> dict[str, tuple[PartitionUnitSpec, ...]]:
        target_ids = [target.id for target in spec.targets]
        if not target_ids:
            raise PartitionSpecError(
                "partition.targets must declare at least one target"
            )
        for target in spec.targets:
            validate_target_id(target.id, label="partition.targets[].id")
        if len(set(target_ids)) != len(target_ids):
            raise PartitionSpecError("partition.targets contains duplicate ids")
        if spec.host not in target_ids:
            raise PartitionSpecError(
                f"partition.host {spec.host!r} must name a declared target; "
                f"declared={sorted(target_ids)}"
            )
        if spec.unassigned != "reject" and spec.unassigned not in target_ids:
            raise PartitionSpecError(
                f"partition.unassigned {spec.unassigned!r} must be \"reject\" "
                f"or one of {sorted(target_ids)}"
            )
        return {
            target.id: target.units
            for target in sorted(spec.targets, key=lambda item: item.id)
        }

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

    def _expand_units(
        self,
        units: tuple[PartitionUnitSpec, ...],
        target_id: str,
        third: frozenset[str],
    ) -> dict[PartitionUnitSpec, frozenset[str]]:
        expanded: dict[PartitionUnitSpec, frozenset[str]] = {}
        for unit in units:
            if unit.kind == "node":
                if unit.id not in self.view.nodes:
                    raise PartitionSpecError(
                        f"target {target_id!r} unit kind node references "
                        f"unknown node {unit.id!r}"
                    )
                members = frozenset({unit.id})
            else:
                scope_members = self._scopes.get(unit.id)
                if not scope_members:
                    raise PartitionSpecError(
                        f"target {target_id!r} unit kind scope references "
                        f"unknown or empty scope {unit.id!r}"
                    )
                members = frozenset(scope_members)
            if not (members - third):
                raise PartitionResolveError(
                    f"target {target_id!r} unit {unit.kind} {unit.id!r} has "
                    "no compute members: every selected node is shared "
                    "infrastructure"
                )
            expanded[unit] = members
        return expanded

    def _resolve_claims(
        self,
        expanded: dict[str, dict[PartitionUnitSpec, frozenset[str]]],
        compute: frozenset[str],
        sides: dict[str, set[str]],
        notes: list[str],
    ) -> None:
        claims: dict[str, dict[str, tuple[int, int]]] = {}
        for target_id in sorted(expanded):
            for unit, members in expanded[target_id].items():
                rank = _unit_rank(unit)
                for name in members & compute:
                    per_target = claims.setdefault(name, {})
                    previous = per_target.get(target_id)
                    if previous is None or rank > previous:
                        per_target[target_id] = rank
        overrides: dict[tuple[str, str], int] = {}
        for name in sorted(claims):
            ranks = claims[name]
            best = max(ranks.values())
            winners = sorted(
                target_id for target_id, rank in ranks.items() if rank == best
            )
            if len(winners) > 1:
                raise PartitionResolveError(
                    f"node {name!r} is claimed by equally specific targets "
                    f"{winners}; declare a node unit or a deeper scope on "
                    "exactly one target"
                )
            winner = winners[0]
            for loser in sorted(ranks):
                if loser == winner:
                    continue
                overrides[(winner, loser)] = overrides.get((winner, loser), 0) + 1
            sides[winner].add(name)
        for (winner, loser), count in sorted(overrides.items()):
            notes.append(
                f"specificity: {winner} overrides {loser} for {count} node(s)"
            )

    def _extend_atomic_regions(
        self,
        sides: dict[str, set[str]],
        compute: frozenset[str],
        notes: list[str],
    ) -> None:
        for region in self._regions:
            members = [name for name in region if name in compute]
            if not members:
                continue
            claimed = sorted(
                {
                    target_id
                    for target_id, assigned in sides.items()
                    for name in members
                    if name in assigned
                }
            )
            if len(claimed) > 1:
                raise PartitionResolveError(
                    "control-flow region "
                    f"{region[0]!r} spans targets {claimed}; control-flow "
                    "regions stay atomic on one target"
                )
            if not claimed:
                continue
            target_id = claimed[0]
            added = [name for name in members if name not in sides[target_id]]
            sides[target_id].update(added)
            if added:
                source = next(
                    (name for name in members if name in sides[target_id] and name not in added),
                    members[0],
                )
                notes.append(
                    f"control-flow unit {region[0]} extended from selection "
                    f"{source} to {target_id}"
                )

    def _fill_unassigned(
        self,
        spec: PartitionSpec,
        sides: dict[str, set[str]],
        compute: frozenset[str],
        notes: list[str],
    ) -> None:
        assigned = set().union(*sides.values()) if sides else set()
        remaining = compute - assigned
        if not remaining:
            return
        if spec.unassigned == "reject":
            preview = sorted(remaining)[:10]
            raise PartitionResolveError(
                f"{len(remaining)} compute node(s) are not covered by any "
                f"target: {preview}"
            )
        sides[spec.unassigned].update(remaining)
        notes.append(
            f"unassigned: {len(remaining)} compute node(s) filled to "
            f"{spec.unassigned}"
        )

    def _check_sides(
        self,
        spec: PartitionSpec,
        sides: dict[str, set[str]],
    ) -> None:
        if not sides.get(spec.host):
            raise PartitionResolveError(
                f"resolved host target {spec.host!r} is empty"
            )
        for target_id in sorted(sides):
            if not sides[target_id]:
                raise PartitionResolveError(
                    f"resolved target {target_id!r} is empty"
                )
        if len(spec.targets) < 2:
            raise PartitionResolveError(
                "a split needs at least two deployment targets"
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
        node = self.view.node(source_name)
        if node is None:
            return None, None
        index = _tensor_port(tensor)
        if index < len(node.output_dtypes):
            shape = node.output_shapes[index] if index < len(
                node.output_shapes
            ) else None
            return node.output_dtypes[index], shape
        node_def = self.node_defs.get(source_name)
        if node_def is not None:
            for attr_name in _DTYPE_ATTRS:
                attr = node_def.attr.get(attr_name)
                if attr is not None and attr.type:
                    from tensorflow.python.framework import dtypes

                    return dtypes.as_dtype(attr.type).name, None
        return None, None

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


def _tensor_port(tensor: str) -> int:
    _, _, port = tensor.rpartition(":")
    return int(port) if port.isdigit() else 0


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
) -> PartitionSpec:
    return PartitionSpec(
        graph_sha256=model.sha256,
        targets=(
            TargetSpec(id="cpu"),
            TargetSpec(
                id="gpu",
                units=tuple(sorted(units, key=lambda unit: unit.key())),
            ),
        ),
        host="cpu",
        unassigned="cpu",
        tags=tuple(sorted(model.tags)) if model.tags else None,
        infrastructure_init_collections=default_init_collections(),
        origin=tuple(
            sorted(
                {"kind": "heuristic", "id": heuristic_id, "parameters": parameters}.items()
            )
        ),
    )


class ScopeHeuristic:
    """Generate an automatic simulated scope plan, or select an explicit scope."""

    id = "scope"

    def __init__(self, scope: str | None = None, *, hardware=None, op_affinity=None) -> None:
        self.scope = scope
        self.hardware = hardware
        self.op_affinity = op_affinity

    def propose(self, model: SavedModelFile) -> PartitionSpec:
        if self.scope is None:
            from annc_partition.partition.scope import Hardware, OpAffinity, generate_scope_spec

            hardware = self.hardware
            if hardware is None:
                hardware = Hardware.cpu_only()
            elif isinstance(hardware, (str, Path)):
                hardware = Hardware.load(hardware)
            elif isinstance(hardware, dict):
                hardware = Hardware.from_payload(hardware)
            policy = self.op_affinity
            if not isinstance(policy, OpAffinity):
                policy = OpAffinity.load(policy)
            return generate_scope_spec(model, hardware, policy)
        resolver = PartitionSpecResolver(model)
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

    def resolve(
        self,
        model: SavedModelFile,
        *,
        config_path: str | Path | PartitionSpec | None = None,
        heuristic: Heuristic | str | None = None,
        prune_dead: bool = False,
        custom_ops: Any = None,
    ) -> ResolvedCandidate:
        """Resolve one candidate source; validity is never claimed here."""
        return self.plan(
            model,
            config_path=config_path,
            heuristic=heuristic,
            prune_dead=prune_dead,
            custom_ops=custom_ops,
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
    ) -> PartitionPlan:
        """Resolve exactly one candidate source without independent validation.

        ``prune_dead`` removes SignatureDef-unreachable nodes before planning.
        The CLI always enables it for connected output; library callers can
        still resolve unpruned candidates for inspection and future extensions.
        ``config_path`` also accepts an already validated in-memory PartitionSpec;
        its model identity is checked by the same resolver as a file-based spec.
        ``custom_ops`` describes ops TensorFlow does not register.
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
        if manual is not None:
            spec = manual
        else:
            strategy = self._heuristic(heuristic)
            if isinstance(strategy, SketchHeuristic):
                spec = strategy.propose(pruned_model, interface=interface)
            else:
                spec = strategy.propose(pruned_model)
            if interface is not None:
                spec = replace(spec, interface=interface)
            elif spec.interface is not None:
                resolved_interface = resolve_explicit_interface(
                    pruned_model, spec.interface, custom_ops=custom_ops
                )
        resolver = PartitionSpecResolver(pruned_model, custom_ops=custom_ops)
        candidate = resolver.resolve(spec)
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
    ) -> ValidatedPlan:
        """Resolve one candidate source and run independent validation."""
        plan = self.plan(
            model,
            config_path=config_path,
            heuristic=heuristic,
            prune_dead=prune_dead,
            custom_ops=custom_ops,
        )
        report = PartitionValidator().validate(
            plan.candidate,
            plan.view,
            plan.model.graph_def,
            plan.model.meta_graph,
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
    ) -> tuple[HeuristicResult, ...]:
        """Run several sources through the same resolve+validate path."""
        validator = PartitionValidator()
        results: list[HeuristicResult] = []
        for heuristic in heuristics:
            try:
                pruned_model, pruned_nodes = (
                    prune_dead_nodes(model) if prune_dead else (model, ())
                )
                spec = heuristic.propose(pruned_model)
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
                    resolve_explicit_interface(
                        pruned_model, spec.interface, custom_ops=custom_ops
                    )
                    if spec.interface is not None
                    else None
                )
                resolver = PartitionSpecResolver(pruned_model, custom_ops=custom_ops)
                candidate = resolver.resolve(spec)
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
                    ),
                    report=report,
                    error=None,
                )
            )
        return tuple(results)

    @staticmethod
    def _heuristic(heuristic: Heuristic | str) -> Heuristic:
        if not isinstance(heuristic, str):
            return heuristic
        factory = BUILTIN_HEURISTICS.get(heuristic)
        if factory is None:
            raise PartitionSpecError(
                f"unknown heuristic id {heuristic!r}; built-in ids: "
                f"{sorted(BUILTIN_HEURISTICS)}"
            )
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
