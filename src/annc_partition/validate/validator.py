"""Independent validation: re-derives every structural claim of a candidate."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from annc_partition.common.errors import stable_json_bytes
from annc_partition.reader.graph import (
    GraphNode,
    GraphView,
    OpCategory,
    shared_infrastructure_nodes,
    tensor_live_nodes,
)
from annc_partition.reader.tensors import (
    _op_defined_dtype, canonical_tensor, node_defs, parse_tensor, serialisable_dtype, tensor_port,
)

if TYPE_CHECKING:
    from annc_partition.partition import CutCandidate

logger = logging.getLogger(__name__)

# Match Scope's resource reads. Each returns one value at port 0, never a flow token.
_RESOURCE_READS = frozenset({
    "TensorArrayGatherV3", "TensorArrayReadV3", "TensorArraySizeV3",
    "ReadVariableOp", "LookupTableFindV2", "VarIsInitializedOp",
})


@dataclass(frozen=True)
class ReportEntry:
    """One structured diagnostic; never a bare 'invalid graph'."""

    severity: str  # error | warning | info
    code: str
    subject: str
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.severity, self.code, self.subject, self.message)

    def to_json_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "subject": self.subject,
            "message": self.message,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Ordered, stable, complete diagnostic record for one candidate."""

    errors: tuple[ReportEntry, ...]
    warnings: tuple[ReportEntry, ...]
    info: tuple[ReportEntry, ...]

    @classmethod
    def build(cls, entries: list[ReportEntry]) -> "ValidationReport":
        ordered = sorted(entries, key=ReportEntry.sort_key)
        by = lambda severity: tuple(  # noqa: E731
            entry for entry in ordered if entry.severity == severity
        )
        return cls(errors=by("error"), warnings=by("warning"), info=by("info"))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "errors": [entry.to_json_dict() for entry in self.errors],
            "warnings": [entry.to_json_dict() for entry in self.warnings],
            "info": [entry.to_json_dict() for entry in self.info],
        }

    def serialize(self) -> bytes:
        return stable_json_bytes(self.to_json_dict())


class PartitionValidator:
    """Re-derives every claim; never trusts resolver guarantees."""

    def validate(
        self,
        candidate: "CutCandidate",
        view: GraphView,
        graph_def: Any,
        meta_graph: Any = None,
        *,
        hardware: Any = None,
    ) -> ValidationReport:
        entries: list[ReportEntry] = []
        sides = {
            side.id: frozenset(side.nodes) for side in candidate.sides
        }
        infrastructure = shared_infrastructure_nodes(
            view, meta_graph, candidate.spec.init_collections()
        )
        compute = frozenset(view.nodes) - infrastructure
        side_of = {
            name: target_id
            for target_id, nodes in sides.items()
            for name in nodes
        }

        self._check_sides(
            candidate, view, infrastructure, compute, sides, side_of, entries
        )
        self._check_references(view, entries)
        self._check_infrastructure_inputs(view, infrastructure, entries)
        self._check_control_flow(view, side_of, entries)
        from annc_partition.validate.placement import check_placement
        placement = check_placement(
            candidate,
            view,
            infrastructure,
            hardware,
            lambda severity, code, subject, message: self._entry(
                entries, severity, code, subject, message
            ),
        )
        self._check_colocation(view, graph_def, side_of, infrastructure, entries, placement)
        self._check_boundary_edges(
            candidate, view, side_of, compute, entries
        )
        self._check_op_crossing(candidate, view, graph_def, entries)
        self._check_boundary_signatures(candidate, view, graph_def, entries)
        report = ValidationReport.build(entries)
        logger.debug(
            "validation report: errors=%d warnings=%d info=%d",
            len(report.errors),
            len(report.warnings),
            len(report.info),
        )
        return report

    @staticmethod
    def _entry(
        entries: list, severity: str, code: str, subject: str, message: str
    ) -> None:
        entries.append(
            ReportEntry(
                severity=severity, code=code, subject=subject, message=message
            )
        )

    def _check_sides(
        self,
        candidate: "CutCandidate",
        view: GraphView,
        infrastructure: frozenset[str],
        compute: frozenset[str],
        sides: dict[str, frozenset[str]],
        side_of: dict[str, str],
        entries: list,
    ) -> None:
        declared = set(candidate.spec.target_ids())
        claimed = set(sides)
        if declared != claimed:
            self._entry(
                entries,
                "error",
                "unknown_side",
                "partition",
                f"claimed target ids differ from the spec; "
                f"missing={sorted(declared - claimed)} "
                f"unexpected={sorted(claimed - declared)}",
            )
        assigned = frozenset().union(*sides.values()) if sides else frozenset()
        for name in sorted(assigned):
            holders = sorted(
                target_id for target_id, nodes in sides.items() if name in nodes
            )
            if len(holders) > 1:
                self._entry(
                    entries,
                    "error",
                    "overlap",
                    name,
                    f"assigned to multiple targets {holders}",
                )
        if assigned != compute:
            missing = sorted(compute - assigned)
            extra = sorted(assigned - compute)
            self._entry(
                entries,
                "error",
                "coverage",
                "partition",
                f"assignment does not cover compute nodes exactly; "
                f"missing={missing[:10]} unexpected={extra[:10]}",
            )
        for target_id in sorted(declared):
            if not sides.get(target_id):
                self._entry(
                    entries,
                    "error",
                    "empty_side",
                    target_id,
                    f"target {target_id!r} has no compute nodes",
                )
        claimed_shared = frozenset(candidate.shared_infrastructure_nodes)
        if claimed_shared != infrastructure:
            self._entry(
                entries,
                "error",
                "shared_infrastructure_mismatch",
                "partition",
                f"claimed shared infrastructure differs from the derived closure; "
                f"missing={sorted(infrastructure - claimed_shared)[:10]} "
                f"unexpected={sorted(claimed_shared - infrastructure)[:10]}",
            )

    def _check_infrastructure_inputs(
        self,
        view: GraphView,
        infrastructure: frozenset[str],
        entries: list,
    ) -> None:
        for edge in view.edges:
            if edge.target in infrastructure and edge.source not in infrastructure:
                if edge.source not in view.nodes:
                    continue
                self._entry(
                    entries,
                    "error",
                    "shared_infrastructure_input",
                    edge.target,
                    f"shared infrastructure node consumes {edge.source!r} from one "
                    "compute target; the duplicated copy on the other side would be "
                    "dangling",
                )

    def _check_references(self, view: GraphView, entries: list) -> None:
        for edge in view.edges:
            if edge.source not in view.nodes:
                self._entry(
                    entries,
                    "error",
                    "unresolved_input",
                    edge.target,
                    f"input {edge.tensor!r} references unknown node {edge.source!r}",
                )

    def _check_control_flow(
        self,
        view: GraphView,
        side_of: dict[str, str],
        entries: list,
    ) -> None:
        from annc_partition.reader.graph import control_flow_regions

        for region in control_flow_regions(view):
            sides = {side_of[name] for name in region if name in side_of}
            if len(sides) > 1:
                self._entry(
                    entries,
                    "error",
                    "control_flow_cut",
                    region[0],
                    f"control-flow region spans {sorted(sides)}; members "
                    f"{region[:10]}",
                )

    def _check_colocation(
        self,
        view: GraphView,
        graph_def: Any,
        side_of: dict[str, str],
        infrastructure: frozenset[str],
        entries: list,
        placement=None,
    ) -> None:
        from annc_partition.reader.graph import colocation_groups

        defs = node_defs(graph_def)
        locations = placement["node_locations"] if placement is not None else {}
        live_compute = None
        variable_consumers: dict[str, set[str]] = {}
        for edge in view.edges:
            if (not edge.control and edge.source in infrastructure
                    and view.nodes[edge.source].op == "VariableV2"):
                variable_consumers.setdefault(edge.source, set()).add(edge.target)
        for group_id, members in colocation_groups(graph_def):
            group = set(members) | {group_id}
            sides = {side_of[name] for name in group if name in side_of}
            devices = {locations[name] for name in group if name in locations}
            if (len(sides) > 1 and group_id in infrastructure
                    and defs[group_id].op == "VariableV2"):
                # Each target keeps a copy of this anchor. Prove the complete
                # lookup group fits on one device per copy, including its axes.
                local = {
                    side: {name for name in group if side_of.get(name) == side}
                    for side in sides
                }
                if all(
                    names <= locations.keys()
                    and len({locations[name] for name in names}) == 1
                    and self._is_local_lookup_group(group_id, names, defs, infrastructure)
                    for names in local.values()
                ):
                    if live_compute is None:
                        live_compute = tensor_live_nodes(view, side_of)
                    if all(
                        defs[name].op in {"Identity", "SaveV2"}
                        or (defs[name].op == "Assign" and name not in live_compute)
                        for name in variable_consumers.get(group_id, ())
                    ):
                        continue
            if len(sides) > 1 or len(devices) > 1:
                self._entry(
                    entries,
                    "error",
                    "colocation_cut",
                    group_id,
                    f"colocation group spans {sorted(sides)}"
                    + (f" and devices {sorted(devices)}" if len(devices) > 1 else "")
                    + f"; members={members[:10]}",
                )

    @staticmethod
    def _is_local_lookup_group(
        anchor: str,
        compute_members: set[str],
        defs: dict[str, Any],
        infrastructure: frozenset[str],
    ) -> bool:
        """Each exported graph retains the variable, its read and the loc:@ labels."""
        lookups, axes = set(), set()
        for name in compute_members:
            node = defs[name]
            if node.op != "GatherV2" or len(node.input) < 3:
                continue
            read_name, port = parse_tensor(node.input[0])
            if port != 0 or read_name not in infrastructure:
                return False
            read = defs[read_name]
            if (read.op != "Identity" or not read.input
                    or canonical_tensor(read.input[0]) != f"{anchor}:0"):
                return False
            lookups.add(name)
            axis, _ = parse_tensor(node.input[2])
            if axis not in compute_members or defs[axis].op != "Const":
                return False
            axes.add(axis)
        return bool(lookups) and compute_members == lookups | axes

    def _check_boundary_edges(
        self,
        candidate: "CutCandidate",
        view: GraphView,
        side_of: dict[str, str],
        compute: frozenset[str],
        entries: list,
    ) -> None:
        expected = {
            (edge.source, edge.target, edge.tensor, edge.index, edge.control)
            for edge in view.edges
            if edge.source in compute
            and edge.target in compute
            and side_of.get(edge.source) != side_of.get(edge.target)
        }
        claimed = {
            (edge.source, edge.target, edge.tensor, edge.index, edge.control)
            for edge in candidate.boundary_edges
        }
        if claimed != expected:
            self._entry(
                entries,
                "error",
                "boundary_edge_mismatch",
                "partition",
                "claimed boundary edges differ from the recomputed cross-target "
                f"edges; missing={sorted(expected - claimed)[:5]} "
                f"unexpected={sorted(claimed - expected)[:5]}",
            )
        for edge in candidate.boundary_edges:
            if (
                side_of.get(edge.source) != edge.source_side
                or side_of.get(edge.target) != edge.target_side
            ):
                self._entry(
                    entries,
                    "error",
                    "boundary_edge_mismatch",
                    edge.tensor,
                    f"edge {edge.source!r} -> {edge.target!r} declares sides "
                    f"{edge.source_side!r} -> {edge.target_side!r}",
                )

    def _check_op_crossing(
        self,
        candidate: "CutCandidate",
        view: GraphView,
        graph_def: Any,
        entries: list,
    ) -> None:
        code_by_category = {
            OpCategory.CONTROL_FLOW: "control_flow_crossing",
            OpCategory.RESOURCE: "resource_crossing",
            OpCategory.SAVE_RESTORE: "save_restore_crossing",
            OpCategory.CUSTOM: "custom_crossing",
        }
        defs = node_defs(graph_def)
        for edge in candidate.boundary_edges:
            source = view.node(edge.source)
            if source is None:
                continue
            code = code_by_category.get(source.category)
            if (source.category == OpCategory.RESOURCE and source.op in _RESOURCE_READS
                    and not edge.control and edge.tensor in (edge.source, f"{edge.source}:0")
                    and edge.evidence == "observed" and edge.dtype is not None
                    and serialisable_dtype(edge.dtype)
                    and edge.source in defs and edge.dtype == _op_defined_dtype(defs[edge.source], 0)):
                continue
            if source.described:
                fault = _contract_fault(edge, source, defs.get(edge.target))
                if fault is None:
                    # A customop contract declares this output, and the consumer
                    # asks for it: the explicit evidence for crossing a boundary.
                    self._entry(
                        entries,
                        "info",
                        "custom_op_described",
                        edge.source,
                        f"custom op {source.op!r} has a customop contract "
                        f"and produces boundary tensor {edge.tensor!r}",
                    )
                    continue
                code, message = fault
            else:
                hint = (
                    "; add a customop contract for the operator (--custom-ops) "
                    "or keep it inside one target"
                    if code == "custom_crossing"
                    else ""
                )
                message = (
                    f"{source.category.value} op produces boundary tensor "
                    f"{edge.tensor!r}{hint}"
                )
            if code is not None:
                # A dtype fault is located by its tensor, a crossing by its producer.
                self._entry(
                    entries,
                    "error",
                    code,
                    edge.tensor if code.startswith("boundary_dtype") else edge.source,
                    message,
                )
            elif edge.evidence == "unknown" and not edge.control:
                self._entry(
                    entries,
                    "warning",
                    "boundary_signature_unknown",
                    edge.tensor,
                    f"producer {edge.source!r} exposes no dtype evidence; the "
                    "communication stage must not invent one",
                )

    def _check_boundary_signatures(
        self,
        candidate: "CutCandidate",
        view: GraphView,
        graph_def: Any,
        entries: list,
    ) -> None:
        """A boundary dtype must be known and be what its consumer asks for.

        The resolver types a tensor from its producer; the consumer's OpDef
        states the same fact from the other end of the edge.
        """
        defs = node_defs(graph_def)
        slots: dict[str, list[int | None]] = {}
        for edge in candidate.boundary_edges:
            if edge.control:
                continue
            source = view.node(edge.source)
            if source is None or source.described:
                # Judged as evidence above, a port beyond its contract included.
                continue
            if edge.dtype is None:
                self._entry(
                    entries,
                    "error",
                    "boundary_dtype_unknown",
                    edge.tensor,
                    f"producer {edge.source!r} has no determinable output dtype; "
                    "boundary dtype must be known",
                )
                continue
            consumer = defs.get(edge.target)
            # Each consumer's slots are mapped once, however many edges end there.
            if edge.target not in slots:
                slots[edge.target] = _data_slots(consumer)
            positions = slots[edge.target]
            index = positions[edge.index] if edge.index < len(positions) else None
            expected = None if index is None else _consumer_input_dtype(consumer, index)
            if expected is not None and expected != edge.dtype:
                self._entry(
                    entries,
                    "error",
                    "boundary_dtype_conflict",
                    edge.tensor,
                    f"consumer {edge.target!r} expects {expected} at input "
                    f"{index}, but producer {edge.source!r} exposes {edge.dtype} "
                    f"for boundary tensor {edge.tensor!r}",
                )

def _contract_fault(
    edge: Any, source: GraphNode, consumer: Any
) -> tuple[str, str] | None:
    """Why a boundary edge of a described custom op cannot cross, or ``None``.

    Only a data edge that carries a declared output is evidence: the candidate
    has to state the dtype the contract declares, and the consumer has to ask
    for it.
    """
    if edge.control:
        return (
            "custom_crossing",
            f"custom op {source.op!r} has a control edge crossing to "
            f"{edge.target!r}; keep the operator and what depends on it inside "
            "one target",
        )
    port = tensor_port(edge.tensor)
    if port >= len(source.output_dtypes):
        return (
            "custom_crossing",
            f"custom op {source.op!r} produces boundary tensor {edge.tensor!r}; "
            f"its contract declares {len(source.output_dtypes)} output(s), so "
            f"port {port} has no dtype",
        )
    declared = source.output_dtypes[port]
    if edge.dtype != declared:
        # The candidate states another dtype than the contract, or none.
        return (
            "boundary_dtype_unknown" if edge.dtype is None else "boundary_dtype_conflict",
            f"custom op {source.op!r} declares {declared} for boundary tensor "
            f"{edge.tensor!r}, but the boundary edge states {edge.dtype}",
        )
    if consumer is None:
        return None
    demanded = _consumer_input(consumer, edge)
    if demanded is not None and demanded[1] != edge.dtype:
        index, expected = demanded
        return (
            "boundary_dtype_conflict",
            f"consumer {edge.target!r} expects {expected} at input {index}, but "
            f"custom op {source.op!r} declares {edge.dtype} for boundary tensor "
            f"{edge.tensor!r}",
        )
    return None


def _data_slots(consumer: Any) -> list[int | None]:
    """Data input index of each NodeDef slot of ``consumer``; ``None`` for a control input."""
    positions, index = [], 0
    for ref in consumer.input if consumer is not None else ():
        if ref.startswith("^"):
            positions.append(None)
        else:
            positions.append(index)
            index += 1
    return positions


def _consumer_input(consumer: Any, edge: Any) -> tuple[int, str] | None:
    """(data input index, dtype) a registered consumer demands for ``edge``.

    ``None`` when the consumer is not registered or the slot is not a data
    input. OpDef input positions count data inputs only; a control input
    holds a NodeDef slot without typing an argument.
    """
    positions = _data_slots(consumer)
    index = positions[edge.index] if edge.index < len(positions) else None
    expected = None if index is None else _consumer_input_dtype(consumer, index)
    return None if expected is None else (index, expected)


def _consumer_input_dtype(consumer: Any, index: int) -> str | None:
    """Dtype a registered consumer demands for its data input ``index``."""
    from tensorflow.python.framework import dtypes, op_def_registry

    op_def = op_def_registry.get(consumer.op)
    if op_def is None:
        return None
    position = 0
    for arg in op_def.input_arg:
        types, count = None, 1
        if arg.number_attr or arg.type_list_attr:
            attr = consumer.attr.get(arg.number_attr or arg.type_list_attr)
            if attr is None:
                return None
            types = list(attr.list.type) if arg.type_list_attr else None
            count = len(types) if types is not None else int(attr.i)
        if position <= index < position + count:
            enum = 0 if arg.is_ref else (
                types[index - position]
                if types is not None
                else _argument_type(consumer, op_def, arg)
            )
            try:
                return dtypes.as_dtype(enum).name if enum else None
            except TypeError:
                # A type this runtime does not know states no input type, the
                # same as an unregistered consumer.
                return None
        position += count
    return None


def _argument_type(consumer: Any, op_def: Any, arg: Any) -> int:
    """A fixed input type, else the node's type attribute or its default."""
    if arg.type:
        return arg.type
    attr = consumer.attr.get(arg.type_attr)
    if attr is not None and attr.type:
        return attr.type
    return next(
        (item.default_value.type for item in op_def.attr
         if item.name == arg.type_attr and item.HasField("default_value")),
        0,
    )
