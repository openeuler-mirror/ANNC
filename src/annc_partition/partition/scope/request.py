"""Conservative request-entry facts, independent of partition search state."""
from __future__ import annotations

from annc_partition.common.errors import PartitionSpecError
from annc_partition.spec.interface import ExplicitInterfaceSpec


def _signature_name(meta_graph):
    names = sorted(meta_graph.signature_def)
    if "serving_default" in names:
        return "serving_default"
    if len(names) == 1:
        return names[0]
    raise PartitionSpecError(
        f"request input selection requires serving_default or exactly one SignatureDef; available={names}")


def request_inputs(view, shared, meta_graph=None, interface: ExplicitInterfaceSpec | None = None):
    """Use the public signature's dense, source-Placeholder inputs.

    Version one deliberately rejects intermediate, optional, sparse/composite
    feeds. Without signatures, exactly one nonshared Placeholder is needed.
    """
    if interface is not None:
        # GraphPartitioner has already resolved this declaration against the
        # graph, including placeholder, port, dtype, and shape checks.
        return tuple(sorted({item.tensor for item in interface.inputs}))

    if meta_graph is not None and meta_graph.signature_def:
        signature = meta_graph.signature_def[_signature_name(meta_graph)]
        tensors = []
        for info in signature.inputs.values():
            if info.WhichOneof('encoding') != 'name' or not info.name:
                raise PartitionSpecError('request input requires dense TensorInfo; sparse/composite feeds unsupported')
            name, separator, port = info.name.rpartition(':')
            if not separator:
                name, port = info.name, '0'
            if not port.isdigit() or int(port) != 0:
                raise PartitionSpecError('request input must be a source Placeholder output :0')
            tensors.append(f'{name}:0')
        if not tensors:
            raise PartitionSpecError('signature has no request inputs')
        inputs = tuple(sorted(set(tensors)))
    else:
        inputs = tuple(f'{name}:0' for name, node in sorted(view.nodes.items())
                       if name not in shared and node.op == 'Placeholder')
        if len(inputs) != 1:
            raise PartitionSpecError('request input discovery requires one nonshared Placeholder or a public signature')
    for tensor in inputs:
        name = tensor[:-2]
        if name in shared or name not in view.nodes or view.nodes[name].op != 'Placeholder':
            raise PartitionSpecError('request input must be a nonshared source Placeholder output :0')
        if any(not edge.control for edge in view.incoming(name)):
            raise PartitionSpecError('request input must be a source Placeholder')
    return inputs


def entry_prefix(view, inputs, shared):
    """Trace tensor ports through transport aliases to first substantive ops.

    IdentityN forwards input j to output j. Control consumers are never request
    processing evidence. Shared infrastructure is not counted as request work.
    """
    prefix, frontier = set(), set()
    for root in inputs:
        pending, seen, reached = [root], set(), set()
        while pending:
            tensor = pending.pop()
            if tensor in seen:
                continue
            seen.add(tensor)
            source, port = tensor.rsplit(':', 1)
            prefix.add(source)
            for edge in view.outgoing(source):
                canonical = edge.tensor if ':' in edge.tensor else f'{edge.tensor}:0'
                if edge.control or canonical != tensor or edge.target in shared:
                    continue
                node = view.nodes[edge.target]
                if node.op in {'Identity', 'IdentityN', 'StopGradient'}:
                    data = sorted((e for e in view.incoming(node.name) if not e.control),
                                  key=lambda e: e.index)
                    output = data.index(edge) if node.op == 'IdentityN' else 0
                    pending.append(f'{node.name}:{output}')
                elif node.op not in {'Const', 'NoOp', 'Placeholder', 'PlaceholderWithDefault'}:
                    reached.add(node.name)
        if not reached:
            raise PartitionSpecError(f'request input {root!r} has no substantive data processing frontier')
        frontier.update(reached)
    return prefix | frontier, frontier
