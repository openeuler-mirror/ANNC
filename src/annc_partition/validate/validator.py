"""Independent validation: re-derives every structural claim of a candidate."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from annc_partition.common.errors import stable_json_bytes
from annc_partition.reader.graph import (
    GraphView,
    OpCategory,
    shared_infrastructure_nodes,
)

if TYPE_CHECKING:
    from annc_partition.partition import CutCandidate

logger = logging.getLogger(__name__)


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
        self._check_colocation(view, graph_def, side_of, entries)
        self._check_quotient(view, side_of, compute, entries)
        self._check_boundary_edges(
            candidate, view, side_of, compute, entries
        )
        self._check_op_crossing(candidate, view, entries)
        self._check_boundary_signatures(candidate, entries)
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
        entries: list,
    ) -> None:
        from annc_partition.reader.graph import colocation_groups

        for group_id, members in colocation_groups(graph_def):
            sides = {side_of[name] for name in members if name in side_of}
            if len(sides) > 1:
                self._entry(
                    entries,
                    "error",
                    "colocation_cut",
                    group_id,
                    f"colocation group spans {sorted(sides)}; members={members[:10]}",
                )

    def _check_quotient(
        self,
        view: GraphView,
        side_of: dict[str, str],
        compute: frozenset[str],
        entries: list,
    ) -> None:
        """Contract by invocation region, not by target.

        A legal ``host pre-processing -> device -> host post-processing`` chain
        becomes three regions and stays acyclic. Only genuine dependencies
        between regions may form a cycle.
        """
        region_of: dict[str, tuple[str, str]] = {}
        for target in sorted(set(side_of.values())):
            members = frozenset(
                name for name in compute if side_of.get(name) == target
            )
            for component in _weak_components(view, members):
                key = (target, component[0])
                for name in component:
                    region_of[name] = key
        adjacency: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for edge in view.edges:
            if edge.source not in region_of or edge.target not in region_of:
                continue
            source = region_of[edge.source]
            target = region_of[edge.target]
            if source == target:
                continue
            adjacency.setdefault(source, set()).add(target)
        cycle = _find_cycle(adjacency)
        if cycle:
            self._entry(
                entries,
                "error",
                "quotient_cycle",
                "partition",
                "the contracted invocation-region graph has a directed cycle: "
                + " -> ".join(f"{target}:{anchor}" for target, anchor in cycle),
            )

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
        entries: list,
    ) -> None:
        code_by_category = {
            OpCategory.CONTROL_FLOW: "control_flow_crossing",
            OpCategory.RESOURCE: "resource_crossing",
            OpCategory.SAVE_RESTORE: "save_restore_crossing",
            OpCategory.CUSTOM: "custom_crossing",
        }
        for edge in candidate.boundary_edges:
            source = view.node(edge.source)
            if source is None:
                continue
            code = code_by_category.get(source.category)
            if source.described:
                # A customop contract declares this operator's outputs; that
                # contract is the explicit evidence for crossing a boundary.
                self._entry(
                    entries,
                    "info",
                    "custom_op_described",
                    edge.source,
                    f"custom op {source.op!r} has a customop contract "
                    f"and produces boundary tensor {edge.tensor!r}",
                )
            elif code is not None:
                hint = (
                    "; add a customop contract for the operator (--custom-ops) "
                    "or keep it inside one target"
                    if code == "custom_crossing"
                    else ""
                )
                self._entry(
                    entries,
                    "error",
                    code,
                    edge.source,
                    f"{source.category.value} op produces boundary tensor "
                    f"{edge.tensor!r}{hint}",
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
        self, candidate: "CutCandidate", entries: list
    ) -> None:
        for edge in candidate.boundary_edges:
            if edge.control or edge.dtype is not None:
                continue
            self._entry(
                entries,
                "error",
                "boundary_dtype_unknown",
                edge.tensor,
                f"producer {edge.source!r} has no determinable output dtype; "
                "boundary dtype must be known",
            )

def _weak_components(
    view: GraphView, members: frozenset[str]
) -> list[tuple[str, ...]]:
    """Weak components of one target over internal data edges."""
    parent = {name: name for name in members}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for edge in view.edges:
        if edge.control:
            continue
        if edge.source in members and edge.target in members:
            left, right = find(edge.source), find(edge.target)
            if left != right:
                parent[max(left, right)] = min(left, right)
    groups: dict[str, list[str]] = {}
    for name in sorted(members):
        groups.setdefault(find(name), []).append(name)
    return [tuple(group) for _, group in sorted(groups.items())]


def _find_cycle(adjacency: dict[Any, set[Any]]) -> list[Any] | None:
    """Return one deterministic directed cycle as a closed path."""
    nodes = sorted(adjacency)
    state: dict[Any, int] = {node: 0 for node in nodes}
    stack: list[Any] = []
    positions: dict[Any, int] = {}

    def visit(node: Any) -> list[Any] | None:
        state[node] = 1
        positions[node] = len(stack)
        stack.append(node)
        for neighbour in sorted(adjacency.get(node, ())):
            if state.get(neighbour, 0) == 1:
                return stack[positions[neighbour]:] + [neighbour]
            if state.get(neighbour, 0) == 0:
                found = visit(neighbour)
                if found:
                    return found
        stack.pop()
        positions.pop(node, None)
        state[node] = 2
        return None

    for node in nodes:
        if state[node] == 0:
            found = visit(node)
            if found:
                return found
    return None
