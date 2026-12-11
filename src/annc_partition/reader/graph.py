"""Graph module: normalized, read-only graph view for inspection and partitioning."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping

from annc_partition.common.config import default_init_collections
from annc_partition.common.errors import PartitionResolveError, PartitionSpecError

if TYPE_CHECKING:
    from annc_partition.spec.custom_ops import CustomOpCatalog


class OpCategory(str, Enum):
    """Static operator categories used by the cut rules."""

    STANDARD = "standard"
    CONTROL_FLOW = "control_flow"
    RESOURCE = "resource"
    SAVE_RESTORE = "save_restore"
    CUSTOM = "custom"


class OpClassifier:
    """Classifies ops against the TensorFlow 2.20 registry."""

    CONTROL_FLOW_OPS = frozenset(
        {
            "Abort",
            "ControlTrigger",
            "Enter",
            "Exit",
            "LoopCond",
            "Merge",
            "NextIteration",
            "Switch",
        }
    )
    RESOURCE_OPS = frozenset(
        {
            "Assign",
            "AssignAdd",
            "AssignSub",
            "AssignVariableOp",
            "HashTableOfVectorsV2",
            "HashTableV2",
            "InitializeHashTableFromTextFileV2",
            "LookupTableFindV2",
            "LookupTableImportV2",
            "MutableHashTableV2",
            "ReadVariableOp",
            "TensorArrayCloseV3",
            "TensorArrayGatherV3",
            "TensorArrayReadV3",
            "TensorArrayScatterV3",
            "TensorArraySizeV3",
            "TensorArrayV3",
            "TensorArrayWriteV3",
            "VarHandleOp",
            "VarIsInitializedOp",
            "Variable",
            "VariableV2",
        }
    )
    SAVE_RESTORE_OPS = frozenset(
        {
            "MergeV2Checkpoints",
            "RestoreV2",
            "SaveV2",
            "ShardedFilename",
            "ShardedFilespec",
        }
    )
    VARIABLE_OPS = frozenset({"Variable", "VariableV2", "VarHandleOp"})

    def __init__(self) -> None:
        from tensorflow.python.framework import op_def_registry

        self._lookup = op_def_registry.get

    def classify(self, op: str) -> OpCategory:
        if self._lookup(op) is None:
            return OpCategory.CUSTOM
        if op in self.CONTROL_FLOW_OPS:
            return OpCategory.CONTROL_FLOW
        if op in self.RESOURCE_OPS:
            return OpCategory.RESOURCE
        if op in self.SAVE_RESTORE_OPS:
            return OpCategory.SAVE_RESTORE
        return OpCategory.STANDARD


@dataclass(frozen=True)
class GraphNode:
    """Static facts about one graph node."""

    name: str
    op: str
    category: OpCategory
    device: str | None
    scope: str
    input_dtypes: tuple[str, ...] = ()
    output_dtypes: tuple[str, ...] = ()
    output_shapes: tuple[Any, ...] = ()
    function: str | None = None
    #: TensorFlow does not register this op and a customop contract describes
    #: it; the contract is the evidence that its outputs may cross a boundary.
    described: bool = False
    colocated_with: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphEdge:
    """A data or control edge between two nodes."""

    tensor: str
    source: str
    target: str
    index: int
    control: bool


@dataclass(frozen=True)
class FunctionDefinition:
    """Summary of one FunctionDef in the graph library."""

    name: str
    node_count: int
    input_args: tuple[str, ...]
    output_args: tuple[str, ...]


@dataclass(frozen=True)
class FunctionCatalog:
    """Function definitions and their call sites; bodies stay opaque."""

    definitions: tuple[FunctionDefinition, ...]
    call_sites: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class OpUsage:
    """Operator histogram entry."""

    op: str
    count: int
    category: OpCategory


class GraphView:
    """Read-only graph view built from a GraphDef."""

    def __init__(
        self,
        label: str,
        nodes: Mapping[str, GraphNode],
        edges: tuple[GraphEdge, ...],
        functions: FunctionCatalog,
        output_dtype_facts: Mapping[str, tuple[tuple[int, str | None], ...]] | None = None,
    ) -> None:
        self._label = label
        self._nodes = MappingProxyType(dict(nodes))
        self._edges = edges
        self._functions = functions
        self._output_dtype_facts = MappingProxyType(dict(
            output_dtype_facts if output_dtype_facts is not None else
            {name: tuple(enumerate(node.output_dtypes)) for name, node in nodes.items()}
        ))
        self._incoming: dict[str, list[GraphEdge]] = defaultdict(list)
        self._outgoing: dict[str, list[GraphEdge]] = defaultdict(list)
        for edge in edges:
            self._incoming[edge.target].append(edge)
            self._outgoing[edge.source].append(edge)

    @classmethod
    def from_graph_def(
        cls,
        graph_def: Any,
        *,
        label: str = "",
        classifier: OpClassifier | None = None,
        custom_ops: "CustomOpCatalog | None" = None,
    ) -> "GraphView":
        """Build the view; ``custom_ops`` describes ops TensorFlow does not register."""
        classifier = classifier or OpClassifier()
        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []
        for node in graph_def.node:
            category = classifier.classify(node.op)
            described = (
                custom_ops.get(node.op)
                if custom_ops is not None and category is OpCategory.CUSTOM
                else None
            )
            nodes[node.name] = GraphNode(
                name=node.name,
                op=node.op,
                category=category,
                device=node.device or None,
                scope=node.name.rsplit("/", 1)[0] if "/" in node.name else "",
                input_dtypes=_input_dtypes(node),
                output_dtypes=_output_dtypes(node, described),
                output_shapes=tuple(_output_shapes(node.attr.get("_output_shapes"))),
                function=_function_name(node),
                described=described is not None,
                colocated_with=tuple(sorted(
                    value.decode("utf-8", errors="replace")[5:]
                    for value in node.attr["_class"].list.s
                    if value.startswith(b"loc:@")
                )) if "_class" in node.attr else (),
            )
            for index, ref in enumerate(node.input):
                source, control = _parse_ref(ref)
                edges.append(
                    GraphEdge(
                        tensor=ref[1:] if control else ref,
                        source=source,
                        target=node.name,
                        index=index,
                        control=control,
                    )
                )
        return cls(
            label=label,
            nodes=nodes,
            edges=tuple(edges),
            functions=_function_catalog(graph_def),
            output_dtype_facts=_observed_output_facts(graph_def, nodes, edges),
        )

    @property
    def label(self) -> str:
        return self._label

    @property
    def nodes(self) -> Mapping[str, GraphNode]:
        return self._nodes

    @property
    def edges(self) -> tuple[GraphEdge, ...]:
        return self._edges

    @property
    def functions(self) -> FunctionCatalog:
        return self._functions

    def node(self, name: str) -> GraphNode | None:
        return self._nodes.get(name)

    def output_dtype(self, name: str, port: int) -> str | None:
        """Observed dtype of an original output port; unknown facts stay ``None``."""
        return dict(self.output_dtype_facts(name)).get(port)

    def output_dtype_facts(self, name: str) -> tuple[tuple[int, str | None], ...]:
        """Immutable facts for declared outputs and ports actually referenced."""
        return self._output_dtype_facts.get(name, ())

    def incoming(self, name: str) -> tuple[GraphEdge, ...]:
        return tuple(self._incoming.get(name, ()))

    def outgoing(self, name: str) -> tuple[GraphEdge, ...]:
        return tuple(self._outgoing.get(name, ()))

    def consumers(self, name: str) -> tuple[str, ...]:
        return tuple(edge.target for edge in self._outgoing.get(name, ()))

    def op_counts(self) -> dict[str, int]:
        return Counter(node.op for node in self._nodes.values())

    def op_inventory(self) -> tuple[OpUsage, ...]:
        counts = self.op_counts()
        categories: dict[str, OpCategory] = {}
        for node in self._nodes.values():
            categories.setdefault(node.op, node.category)
        return tuple(
            OpUsage(op=op, count=counts[op], category=categories[op])
            for op in sorted(counts)
        )

    def device_counts(self) -> dict[str, int]:
        counts = Counter(node.device or "<unset>" for node in self._nodes.values())
        return dict(sorted(counts.items()))

    def placeholders(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                node.name
                for node in self._nodes.values()
                if node.op in {"Placeholder", "PlaceholderWithDefault"}
            )
        )

def _parse_ref(ref: str) -> tuple[str, bool]:
    control = ref.startswith("^")
    if control:
        ref = ref[1:]
    base = ref.rsplit(":", 1)[0] if ":" in ref else ref
    return base, control


def scope_index(view: GraphView) -> dict[str, tuple[str, ...]]:
    """Map every scope path (and its ancestor prefixes) to member node names."""
    paths: set[str] = set()
    for node in view.nodes.values():
        scope = node.scope
        while scope:
            paths.add(scope)
            scope = scope.rsplit("/", 1)[0] if "/" in scope else ""
    names = sorted(view.nodes)
    return {
        path: tuple(
            name
            for name in names
            if name == path or name.startswith(path + "/")
        )
        for path in sorted(paths)
    }


def colocation_groups(graph_def: Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """(group_id, members) parsed from _class loc:@ constraints; may be empty."""
    members: dict[str, set[str]] = {}
    for node in graph_def.node:
        attr = node.attr.get("_class")
        if attr is None:
            continue
        for label in attr.list.s:
            text = label.decode("utf-8", errors="replace")
            if text.startswith("loc:@"):
                members.setdefault(text[len("loc:@"):], set()).add(node.name)
    return tuple(
        (group_id, tuple(sorted(members[group_id]))) for group_id in sorted(members)
    )


def control_flow_regions(view: GraphView) -> tuple[tuple[str, ...], ...]:
    """Atomic regions: control-flow nodes joined by any edge, union-find style."""
    flow_nodes = {
        name
        for name, node in view.nodes.items()
        if node.category == OpCategory.CONTROL_FLOW
    }
    parent: dict[str, str] = {name: name for name in flow_nodes}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for edge in view.edges:
        if edge.source in flow_nodes and edge.target in flow_nodes:
            left, right = find(edge.source), find(edge.target)
            if left != right:
                parent[max(left, right)] = min(left, right)

    regions: dict[str, set[str]] = {}
    for name in flow_nodes:
        regions.setdefault(find(name), set()).add(name)
    return tuple(
        tuple(sorted(members)) for _, members in sorted(regions.items())
    )


INFRA_WRITE_OPS = frozenset({"Assign", "AssignAdd", "AssignSub", "AssignVariableOp"})

INFRA_READ_OPS = frozenset({"Identity", "ReadVariableOp"})


def producer_map(view: GraphView) -> dict[str, set[str]]:
    """Direct producers of each node over data and control edges.

    Sources absent from the view (dangling references) are skipped.
    """
    producers: dict[str, set[str]] = {}
    for edge in view.edges:
        if edge.source in view.nodes:
            producers.setdefault(edge.target, set()).add(edge.source)
    return producers


def tensor_live_nodes(
    view: GraphView, roots: Any
) -> frozenset[str]:
    """Nodes reachable backwards from explicit data tensor references.

    Missing roots are rejected rather than silently producing an empty
    closure. Callers that tolerate stale signature roots must filter them
    before calling this function.
    """
    producers = producer_map(view)
    live: set[str] = set()
    stack: list[str] = []
    for root in roots:
        name = root[1:] if root.startswith("^") else root
        name = name.rsplit(":", 1)[0] if ":" in name else name
        if name not in view.nodes:
            raise PartitionResolveError(f"liveness root {root!r} references unknown node {name!r}")
        if name not in live:
            live.add(name)
            stack.append(name)
    while stack:
        name = stack.pop()
        for source in producers.get(name, ()):
            if source not in live:
                live.add(source)
                stack.append(source)
    return frozenset(live)


def signature_live_nodes(
    view: GraphView, meta_graph: Any = None
) -> frozenset[str] | None:
    """Nodes reachable backwards from SignatureDef inputs and outputs.

    The result includes public inputs even when they feed only dead branches,
    so pruning cannot remove a tensor named by a signature. ``None`` means the
    meta graph exposes no signature with outputs and liveness pruning is not
    applicable.
    """
    signatures = getattr(meta_graph, "signature_def", None)
    if not signatures:
        return None
    roots: set[str] = set()
    has_output = False
    for signature in signatures.values():
        for info in signature.inputs.values():
            roots.add(_parse_ref(info.name)[0])
        for info in signature.outputs.values():
            roots.add(_parse_ref(info.name)[0])
            has_output = True
    if not has_output:
        return None
    return tensor_live_nodes(view, tuple(root for root in roots if root in view.nodes))


def shared_infrastructure_nodes(
    view: GraphView,
    meta_graph: Any = None,
    init_collections: tuple[str, ...] | None = None,
    live_nodes: frozenset[str] | None = None,
) -> frozenset[str]:
    """Variables plus the init/save/read closure kept intact on both sides.

    Seeds are variable nodes, writes that target a variable, reads that only
    consume a variable, and the SaverDef and init-collection roots. The closure
    walks producers transitively, so initializers, restore values and save ops
    stay together with the variables they serve. TF1 variable import needs the
    ``*/read`` node next to every VariableV2, so reads stay shared too.

    When ``live_nodes`` is given, variable writes are seeded only if they are
    live. This keeps dead training updates (for example BatchNorm moving-average
    assignments in an inference SavedModel) from pulling the whole upstream
    activation graph into the shared closure.
    """
    collections = (
        tuple(init_collections)
        if init_collections is not None
        else default_init_collections()
    )
    by_name = view.nodes
    producers = producer_map(view)

    variables = {
        name
        for name, node in by_name.items()
        if node.op in OpClassifier.VARIABLE_OPS
    }
    seeds = set(variables)
    for name, node in by_name.items():
        if node.op not in (INFRA_WRITE_OPS | INFRA_READ_OPS):
            continue
        if not (producers.get(name, set()) & variables):
            continue
        if node.op in INFRA_WRITE_OPS and live_nodes is not None:
            if name not in live_nodes:
                continue
        seeds.add(name)
    if meta_graph is not None:
        seeds.update(_infrastructure_roots(meta_graph, by_name, collections))

    closure = set(seeds)
    stack = list(seeds)
    while stack:
        name = stack.pop()
        for source in producers.get(name, ()):
            if source not in closure:
                closure.add(source)
                stack.append(source)
    return frozenset(closure)


def _infrastructure_roots(
    meta_graph: Any,
    by_name: Mapping[str, GraphNode],
    init_collections: tuple[str, ...],
) -> set[str]:
    """SaverDef and init-collection roots resolved to nodes present in the view."""
    refs: list[str] = []
    saver_def = getattr(meta_graph, "saver_def", None)
    if saver_def is not None:
        refs.extend(
            (
                saver_def.save_tensor_name,
                saver_def.restore_op_name,
                saver_def.filename_tensor_name,
            )
        )
    collections = getattr(meta_graph, "collection_def", None)
    if collections is not None:
        for key in init_collections:
            collection = collections.get(key)
            if collection is None:
                continue
            refs.extend(collection.node_list.value)
            refs.extend(
                value.decode("utf-8", errors="replace")
                for value in collection.bytes_list.value
            )
    roots: set[str] = set()
    for ref in refs:
        name = ref.rsplit(":", 1)[0] if ":" in ref else ref
        if name.startswith("^"):
            name = name[1:]
        if name in by_name:
            roots.add(name)
    return roots


@lru_cache(maxsize=None)
def _dtype_name(value: int) -> str:
    from tensorflow.python.framework import dtypes

    return dtypes.as_dtype(value).name


def _dtype_names(attr: Any) -> list[str]:
    if attr is None:
        return []
    return [_dtype_name(value) for value in attr.list.type]


def _input_dtypes(node: Any) -> tuple[str, ...]:
    """Raw input ports from OpDef, retaining reference flags and defaults."""
    from tensorflow.python.framework import op_def_registry

    definition = op_def_registry.get(node.op)
    if definition is None:
        attr = node.attr.get("InputTypes")
        return (_dtype_name(attr.type),) if attr is not None and attr.type else tuple(_dtype_names(attr))
    defaults = {item.name: item.default_value for item in definition.attr
                if item.HasField("default_value")}

    def attribute(name):
        return node.attr.get(name, defaults.get(name))

    result = []
    for arg in definition.input_arg:
        if arg.type_list_attr:
            value = attribute(arg.type_list_attr)
            if value is None:
                return ()
            types = value.list.type
        else:
            value = attribute(arg.type_attr) if arg.type_attr else None
            dtype = arg.type or (value.type if value is not None else 0)
            count = attribute(arg.number_attr) if arg.number_attr else None
            if not dtype or (arg.number_attr and count is None):
                return ()
            types = [dtype] * (count.i if count is not None else 1)
        try:
            result.extend(_dtype_name(dtype + 100 if arg.is_ref and dtype < 100 else dtype)
                          for dtype in types)
        except TypeError:
            return ()
    return tuple(result)


def _observed_output_facts(graph_def, nodes, edges):
    from annc_partition.reader.tensors import observed_dtype, output_arity

    referenced = defaultdict(set)
    for edge in edges:
        if not edge.control:
            suffix = edge.tensor.rsplit(":", 1)[-1]
            referenced[edge.source].add(int(suffix) if suffix.isdigit() else 0)
    facts = {}
    for node_def in graph_def.node:
        node = nodes[node_def.name]
        arity = output_arity(node_def)
        ports = referenced[node.name] | set(range(len(node.output_dtypes)))
        ports.update(range(arity) if arity is not None else (0,))
        facts[node.name] = tuple((port, observed_dtype(node, node_def, port))
                                 for port in sorted(ports))
    return facts


def _output_dtypes(node: Any, described: Any) -> tuple[str, ...]:
    """Output dtypes of one node: its own ``OutputTypes``, else the contract.

    The graph stays the source of truth. A contract only fills what the node
    does not carry, and a node that contradicts it is a configuration error.
    A contract that names a node attribute takes each node's types from it,
    so one operator can serve nodes of different types.
    """
    attr = node.attr.get("OutputTypes")
    # The node's own OutputTypes is a list of types, or a single type.
    observed = (
        (_dtype_name(attr.type),) if attr is not None and attr.type
        else tuple(_dtype_names(attr))
    )
    if described is None:
        return observed
    declared = _contract_dtypes(node, described)
    if observed and observed != declared:
        raise PartitionSpecError(
            f"custom op {node.op!r} node {node.name!r}: OutputTypes "
            f"{list(observed)} differ from the contract {list(declared)}"
        )
    return declared


def _contract_dtypes(node: Any, contract: Any) -> tuple[str, ...]:
    """The output dtypes the operator's contract states for this node."""
    attribute = contract.output_types_attr
    if attribute is None:
        return contract.output_dtypes
    value = node.attr.get(attribute)
    where = (
        f"custom op {node.op!r} node {node.name!r}: "
        f"io.output_types_attr {attribute!r}"
    )
    if value is None:
        raise PartitionSpecError(f"{where} names an attribute the node does not carry")
    # One type for the only output, or one per output as an OpDef's type_list_attr.
    enums = [value.type] if not value.HasField("list") else list(value.list.type)
    if not enums:
        raise PartitionSpecError(f"{where} does not carry a dtype")
    try:
        return tuple(_dtype_name(enum) for enum in enums)
    except TypeError:
        raise PartitionSpecError(
            f"{where} stores {enums}, which are not TensorFlow dtypes"
        ) from None


def _output_shapes(attr: Any) -> list[Any]:
    if attr is None:
        return []
    shapes: list[Any] = []
    for shape in attr.list.shape:
        if shape.unknown_rank:
            shapes.append(None)
        else:
            shapes.append([dim.size if dim.size >= 0 else "?" for dim in shape.dim])
    return shapes


def _function_name(node: Any) -> str | None:
    attr = node.attr.get("f")
    if attr is None or not attr.func.name:
        return None
    return attr.func.name


def _function_catalog(graph_def: Any) -> FunctionCatalog:
    definitions = tuple(
        FunctionDefinition(
            name=function.signature.name,
            node_count=len(function.node_def),
            input_args=tuple(arg.name for arg in function.signature.input_arg),
            output_args=tuple(arg.name for arg in function.signature.output_arg),
        )
        for function in graph_def.library.function
    )
    call_sites = tuple(
        (node.name, node.attr["f"].func.name)
        for node in graph_def.node
        if _function_name(node)
    )
    return FunctionCatalog(definitions=definitions, call_sites=call_sites)
