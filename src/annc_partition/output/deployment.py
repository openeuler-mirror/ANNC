"""Explicit, offline TensorFlow placement binding for physical exports."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

from annc_partition.common.errors import PlannerError
from annc_partition.partition import spec_sha256


class DeviceBindingError(PlannerError):
    """A physical placement cannot be bound to the requested local devices."""


def local_device(value: str) -> str:
    """Canonicalize a concrete local CPU/GPU ordinal, rejecting remote jobs."""
    import tensorflow as tf
    if not isinstance(value, str) or not value:
        raise DeviceBindingError('device binding requires a nonempty TensorFlow device name')
    try:
        parsed = tf.DeviceSpec.from_string(value)
    except (TypeError, ValueError) as exc:
        raise DeviceBindingError(f"invalid local TensorFlow device {value!r}") from exc
    if (parsed.job is not None or parsed.replica is not None or parsed.task is not None
            or parsed.device_type not in {'CPU', 'GPU'}
            or parsed.device_index is None or parsed.device_index < 0):
        raise DeviceBindingError(f"device binding requires a concrete local CPU/GPU device: {value!r}")
    return f'/device:{parsed.device_type}:{parsed.device_index}'


def prepare_bindings(plan, hardware, bindings):
    """Check complete machine-local maps against canonical Hardware facts."""
    candidate = plan.candidate
    if hardware is None or not isinstance(bindings, Mapping):
        raise DeviceBindingError('physical export requires Hardware and an explicit TensorFlow device binding')
    machines = dict(candidate.target_machines)
    if set(bindings) != set(machines.values()):
        raise DeviceBindingError('device binding must cover target machines exactly')
    devices = {device.id: device for device in hardware.devices}
    result = {}
    for target in candidate.spec.targets:
        raw = bindings[target.machine_id]
        if not isinstance(raw, Mapping) or set(raw) != {'devices', 'generated_device_id'}:
            raise DeviceBindingError(
                f'{target.id}: device binding requires devices and explicit generated_device_id')
        generated = raw['generated_device_id']
        if not isinstance(generated, str) or not generated:
            raise DeviceBindingError(f'{target.id}: generated_device_id must name a logical device')
        required = {group.device_id for group in target.devices} | {generated}
        mapping = raw['devices']
        if not isinstance(mapping, Mapping) or set(mapping) != required:
            raise DeviceBindingError(f'{target.id}: device binding must cover declared and generated logical devices exactly')
        normalized = {}
        for logical, value in mapping.items():
            fact = devices.get(logical)
            if fact is None or fact.machine_id != target.machine_id:
                raise DeviceBindingError(f'{target.id}: unknown or cross-machine device {logical!r}')
            physical = local_device(value)
            if fact.type != physical.split(':')[1].lower():
                raise DeviceBindingError(f'{target.id}: device type mismatch for {logical!r}')
            normalized[logical] = physical
        if len(set(normalized.values())) != len(normalized):
            raise DeviceBindingError(f'{target.id}: logical devices cannot alias the same local device')
        result[target.id] = {'devices': normalized, 'generated_device_id': generated}
    return result


def _function_refs(node, names):
    refs = {node.op} if node.op in names else set()
    def visit(attr):
        if attr.HasField('func'):
            refs.add(attr.func.name)
            for nested in attr.func.attr.values():
                visit(nested)
        for func in attr.list.func:
            refs.add(func.name)
            for nested in func.attr.values():
                visit(nested)
    for attr in node.attr.values():
        visit(attr)
    return refs


def bind_saved_model(data: bytes, plan, target_id: str, bindings, hardware):
    """Bind owned nodes and reachable functions; record shared snapshots as unresolved.

    New bindings replace source device declarations in this export copy.
    This writes declarations only; it does not load or execute the model.
    """
    from tensorflow.core.protobuf import saved_model_pb2
    saved = saved_model_pb2.SavedModel.FromString(data)
    tags = set(plan.tags)
    selected = [meta for meta in saved.meta_graphs if set(meta.meta_info_def.tags) == tags]
    if len(selected) != 1:
        raise DeviceBindingError('physical export requires exactly one selected MetaGraph')
    meta_copy = type(selected[0])()
    meta_copy.CopyFrom(selected[0])
    del saved.meta_graphs[:]
    meta = saved.meta_graphs.add()
    meta.CopyFrom(meta_copy)
    target = plan.candidate.spec.target(target_id)
    binding = bindings[target_id]
    mapping = binding['devices']
    generated_device = mapping[binding['generated_device_id']]
    owned = set(plan.candidate.side_nodes(target_id))
    logical = dict(plan.candidate.node_devices)
    unresolved = set(plan.candidate.shared_infrastructure_nodes)
    placed = {}
    generated_nodes = []
    graph = meta.graph_def
    functions = {function.signature.name: function for function in graph.library.function}
    for node in graph.node:
        if node.name in unresolved:
            if _function_refs(node, functions):
                node.device = generated_device
                placed[node.name] = generated_device
                generated_nodes.append(node.name)
            continue
        if node.name in owned:
            device = mapping[logical[node.name]]
        else:
            device = generated_device
            generated_nodes.append(node.name)
        node.device = device
        placed[node.name] = device
    _check_colocation_devices(graph, placed)
    function_devices = {}
    pending = []
    for node in graph.node:
        refs = _function_refs(node, functions)
        pending.extend((ref, placed[node.name], ()) for ref in refs if node.name in placed)
    while pending:
        name, device, chain = pending.pop()
        if name not in functions or name in chain:
            raise DeviceBindingError(f'unknown or recursive function placement: {name!r}')
        previous = function_devices.get(name)
        if previous is not None:
            if previous != device:
                raise DeviceBindingError(f'function {name!r} is called from multiple devices')
            continue
        function_devices[name] = device
        for node in functions[name].node_def:
            node.device = device
            pending.extend((ref, device, (*chain, name)) for ref in _function_refs(node, functions))
    # SavedObjectGraph functions are callable trackable methods even when no
    # retained GraphDef node calls them. Keep their FunctionDefs loadable too.
    for name in meta.object_graph_def.concrete_functions:
        if name not in function_devices:
            pending.append((name, generated_device, ()))
    while pending:
        name, device, chain = pending.pop()
        if name not in functions or name in chain:
            raise DeviceBindingError(f'unknown or recursive function placement: {name!r}')
        previous = function_devices.get(name)
        if previous is not None:
            if previous != device:
                raise DeviceBindingError(f'function {name!r} is called from multiple devices')
            continue
        function_devices[name] = device
        for node in functions[name].node_def:
            node.device = device
            pending.extend((ref, device, (*chain, name)) for ref in _function_refs(node, functions))
    retained = [function for function in graph.library.function if function.signature.name in function_devices]
    del graph.library.function[:]
    graph.library.function.extend(retained)
    # Inference exports retain only the function closure; gradient registrations
    # are training metadata, and may otherwise refer to removed functions.
    del graph.library.gradient[:]
    output = saved.SerializeToString(deterministic=True)
    device_types = {device.id: device.type for device in hardware.devices if device.id in mapping}
    artifact = {
        'schema_version': 2, 'target': target_id, 'machine_id': target.machine_id,
        'partition_spec_sha256': spec_sha256(plan.candidate.spec),
        'saved_model_sha256': hashlib.sha256(output).hexdigest(),
        'devices': mapping, 'device_types': device_types,
        'generated_device_id': binding['generated_device_id'],
        'generated_nodes': sorted(generated_nodes),
        'node_devices': dict(sorted(placed.items())),
        'function_devices': dict(sorted(function_devices.items())),
        'unresolved_shared_nodes': sorted(
            (unresolved & {node.name for node in graph.node}) - set(placed)),
    }
    return output, artifact


def _check_colocation_devices(graph, placed):
    """Reject a binding that contradicts a retained loc:@ device group."""
    nodes = {node.name: node for node in graph.node}
    checked = set()
    for node in graph.node:
        classes = node.attr.get('_class')
        if classes is None:
            continue
        for value in classes.list.s:
            if not value.startswith(b'loc:@'):
                continue
            other_name = value[5:].decode('utf-8', errors='replace')
            other = nodes.get(other_name)
            if other is None:
                raise DeviceBindingError(
                    f'colocation group references missing node {other_name!r}')
            pair = tuple(sorted((node.name, other_name)))
            if pair in checked or not (node.name in placed or other_name in placed):
                continue
            checked.add(pair)
            first = placed.get(node.name, node.device)
            second = placed.get(other_name, other.device)
            if not first or not second:
                raise DeviceBindingError(
                    f'colocation group {pair!r} includes a node without a concrete device')
            try:
                first = local_device(first)
                second = local_device(second)
            except DeviceBindingError as exc:
                raise DeviceBindingError(
                    f'colocation group {pair!r} includes a node without a concrete device') from exc
            if first != second:
                raise DeviceBindingError(
                    f'colocation group {pair!r} binds nodes to different devices: '
                    f'{first} and {second}')
