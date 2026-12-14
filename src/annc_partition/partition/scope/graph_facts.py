"""Pure original-graph facts shared by Scope analysis and independent checks."""
from annc_partition.reader.graph import OpCategory, OpClassifier


def _state_dtype(dtype):
    return dtype in {"resource", "variant"} or bool(dtype and dtype.endswith("_ref"))


def _raw_edge(view, edge):
    if edge.control or edge.source not in view.nodes:
        return False
    _, sep, suffix = edge.tensor.rpartition(":")
    port = int(suffix) if sep and suffix.isdigit() else 0
    dtype = view.output_dtype(edge.source, port)
    if dtype in {"resource", "variant"}:
        return True
    if not _state_dtype(dtype):
        return False
    consumer = view.nodes[edge.target]
    index = sum(not other.control and other.index < edge.index
                for other in view.incoming(edge.target))
    expected = consumer.input_dtypes[index] if index < len(consumer.input_dtypes) else None
    return expected is None or _state_dtype(expected)


def transferable_output(view, edge):
    """Recognize described custom values and numeric resource reads."""
    if edge.control:
        return False
    source = view.nodes[edge.source]
    if source.category not in {OpCategory.CUSTOM, OpCategory.RESOURCE}:
        return False
    if source.category == OpCategory.CUSTOM and not source.described:
        return False
    suffix = edge.tensor.rsplit(":", 1)[-1]
    dtype = view.output_dtype(source.name, int(suffix) if suffix.isdigit() else 0)
    if dtype is None or _state_dtype(dtype):
        return False
    return source.category != OpCategory.RESOURCE or source.op in {
        "TensorArrayGatherV3", "TensorArrayReadV3", "TensorArraySizeV3",
        "ReadVariableOp", "LookupTableFindV2", "VarIsInitializedOp",
    }


def resource_owners(view, infrastructure, node_devices, devices):
    """Derive state families and ownership demands independently of planning."""
    def has_state(name):
        return any(_state_dtype(dtype) for _, dtype in view.output_dtype_facts(name))

    alias_nodes = {edge.target for edge in view.edges if edge.source in infrastructure
                   and edge.target in infrastructure and _raw_edge(view, edge)}
    roots = sorted(name for name in infrastructure if view.nodes[name].op in OpClassifier.VARIABLE_OPS
                   or (name not in alias_nodes and has_state(name)))
    results = []
    for root in roots:
        family, pending, raw_targets = {root}, [root], set()
        while pending:
            name = pending.pop()
            for edge in view.outgoing(name):
                raw = _raw_edge(view, edge)
                if not raw and not (has_state(name) and edge.target in infrastructure and not edge.control):
                    continue
                if raw and edge.target in node_devices:
                    raw_targets.add(edge.target)
                elif edge.target in infrastructure and edge.target not in family:
                    family.add(edge.target)
                    pending.append(edge.target)
        consumer_devices = sorted({node_devices[name] for name in raw_targets
                                   if node_devices[name] in devices})
        machines = sorted({devices[device].machine_id for device in consumer_devices})
        results.append({"node": root, "family_nodes": sorted(family),
                        "consumer_nodes": sorted(raw_targets), "consumer_machines": machines,
                        "consumer_devices": consumer_devices,
                        "owner_machine": machines[0] if len(machines) == 1 else None,
                        "owner_device": consumer_devices[0] if len(consumer_devices) == 1 else None})
    return results
