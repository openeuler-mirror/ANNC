"""Port-aware observations without loading or running either input graph."""

from __future__ import annotations

from typing import Any
import re

from annc_partition.merge.contract import base, fail


def serial(proto: Any) -> bytes:
    return proto.SerializeToString(deterministic=True)


def op_catalog(models: dict) -> dict:
    result = {}
    for model in models.values():
        for op in model.meta_graph.meta_info_def.stripped_op_list.op:
            if op.name in result and serial(result[op.name]) != serial(op):
                fail("merge_op_conflict", op.name, "different embedded OpDefs")
            result[op.name] = op
        for fn in model.graph_def.library.function:
            result.setdefault(fn.signature.name, fn.signature)
    return result


def outputs(node: Any, catalog: dict) -> list[int | None] | None:
    from tensorflow.python.framework import op_def_registry

    op = catalog.get(node.op)
    if op is None:
        op = op_def_registry.get(node.op)
    if op is None:
        return None
    defaults = {a.name: a.default_value for a in op.attr if a.HasField("default_value")}
    def attr(name):
        return node.attr.get(name, defaults.get(name))
    result = []
    for arg in op.output_arg:
        if arg.type_list_attr:
            value = attr(arg.type_list_attr)
            if value is None:
                return None
            types = [int(t) or None for t in value.list.type]
        else:
            count = 1
            if arg.number_attr:
                value = attr(arg.number_attr)
                if value is None:
                    return None
                count = value.i
            value = attr(arg.type_attr) if arg.type_attr else None
            dtype = int(arg.type or (value.type if value is not None else 0)) or None
            types = [dtype] * count
        result.extend(t + 100 if t is not None and arg.is_ref and t < 100 else t for t in types)
    return result


def signature(node: Any, tensor: str, catalog: dict) -> tuple[int | None, list | None]:
    if not isinstance(tensor, str) or re.fullmatch(r"[^:^\s]+:[0-9]+", tensor) is None:
        fail("merge_reference", str(tensor), "expected a tensor name with a nonnegative output port")
    try:
        port = int(tensor.rsplit(":", 1)[1])
    except ValueError:
        fail("merge_reference", tensor, "invalid output port")
    types = outputs(node, catalog)
    if types is not None and port >= len(types):
        fail("merge_port", tensor, f"operation has {len(types)} outputs")
    dtype = types[port] if types is not None else None
    shapes = node.attr.get("_output_shapes")
    shape = None
    proto = None
    if shapes is not None and port < len(shapes.list.shape):
        proto = shapes.list.shape[port]
    elif node.op in {"Placeholder", "PlaceholderWithDefault"} and port == 0 and "shape" in node.attr:
        proto = node.attr["shape"].shape
    if proto is not None and not proto.unknown_rank:
        shape = [d.size if d.size >= 0 else None for d in proto.dim]
    return dtype, shape


def check_graph(nodes: list, catalog: dict, subject: str) -> None:
    by = {n.name: n for n in nodes}
    if len(by) != len(nodes):
        fail("merge_name_collision", subject, "duplicate node names; pre-namespace inputs explicitly")
    for n in nodes:
        for ref in n.input:
            if re.fullmatch(r"\^[^:^\s]+|[^:^\s]+(?::[0-9]+)?", ref) is None:
                fail("merge_reference", n.name, f"malformed graph input {ref!r}")
            source = base(ref)
            if source not in by:
                fail("merge_dangling", n.name, f"missing input {ref}")
            if ref.startswith("^"):
                if ":" in ref:
                    fail("merge_control", n.name, f"control edge must reference an operation: {ref}")
            else:
                # Validate all observable output ports, not just seam ports.
                signature(by[source], ref if ":" in ref else ref + ":0", catalog)


def components(nodes: list) -> list[set[str]]:
    """Iterative Kosaraju: large graphs must not depend on recursion limits."""
    edges = {n.name: [base(r) for r in n.input] for n in nodes}
    reverse = {n: [] for n in edges}
    for target, sources in edges.items():
        for source in sources:
            reverse[source].append(target)
    seen, order = set(), []
    for start in edges:
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(edges[start]))]
        while stack:
            name, children = stack[-1]
            child = next(children, None)
            if child is None:
                order.append(name)
                stack.pop()
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(edges[child])))
    seen, groups = set(), []
    for start in reversed(order):
        if start in seen:
            continue
        group, todo = set(), [start]
        seen.add(start)
        while todo:
            name = todo.pop()
            group.add(name)
            for child in reverse[name]:
                if child not in seen:
                    seen.add(child)
                    todo.append(child)
        groups.append(group)
    return groups


def check_new_cycles(nodes: list, originals: dict, origins: dict) -> None:
    memberships = {}
    for alias, original in originals.items():
        for index, group in enumerate(components(original)):
            for name in group:
                memberships[(alias, name)] = (alias, index)
    by = {n.name: n for n in nodes}
    for group in components(nodes):
        cyclic = len(group) > 1 or any(base(r) == next(iter(group)) for r in by[next(iter(group))].input)
        if cyclic and len({memberships[origins[n]] for n in group}) > 1:
            fail("merge_cycle", sorted(group)[0], "rewiring creates a cycle between previously distinct components")
        if cyclic and len(group) == 1:
            name = next(iter(group))
            alias, old_name = origins[name]
            old = next(n for n in originals[alias] if n.name == old_name)
            if not any(base(r) == old_name for r in old.input):
                fail("merge_cycle", name, "rewiring creates a self cycle")
