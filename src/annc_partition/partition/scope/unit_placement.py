"""Independently check fine-unit locations against original graph facts.

This checker does not accept planner hyperedges, affinity modes or cut costs as
proof. Missing ownership, kernel facts and capacity remain explicit unknowns.
"""
from __future__ import annotations

from math import isfinite

from annc_partition.hardware import Hardware
from annc_partition.reader.graph import OpCategory, control_flow_regions, shared_infrastructure_nodes
from .graph_facts import _raw_edge, resource_owners, transferable_output
from .route_objective import evaluate_route_objective


def canonical_tensor(tensor):
    name, sep, port = tensor.rpartition(':')
    return f'{name}:{int(port)}' if sep and port.isdigit() else f'{tensor}:0'


class _Components:
    """Independent iterative closure over original graph node identities."""

    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        while self.parent[name] != name:
            self.parent[name] = self.parent[self.parent[name]]
            name = self.parent[name]
        return name

    def join(self, names):
        roots = sorted({self.find(name) for name in names if name in self.parent})
        for root in roots[1:]:
            self.parent[root] = roots[0]

    def groups(self):
        groups = {}
        for name in self.parent:
            groups.setdefault(self.find(name), set()).add(name)
        return tuple(groups.values())


def _check_hard_units(graph, compute, node_devices, errors):
    """Rebuild occupied-prefix scopes and mandatory graph closures directly."""
    components, scopes = _Components(compute), {}
    for name in sorted(compute):
        parts, parent = name.split('/'), ''
        for index in range(1, len(parts)):
            prefix = '/'.join(parts[:index])
            if prefix in graph.nodes:
                break
            parent = prefix
        if parent:
            scopes.setdefault(parent, set()).add(name)
    for members in scopes.values():
        components.join(members)
    for members in control_flow_regions(graph):
        components.join(members)
    for edge in graph.edges:
        if edge.source not in compute or edge.target not in compute:
            continue
        producer = graph.nodes[edge.source]
        if (edge.control or _raw_edge(graph, edge) or
                producer.category != OpCategory.STANDARD and not transferable_output(graph, edge)):
            components.join((edge.source, edge.target))
    for members in components.groups():
        if len({node_devices[name] for name in members if name in node_devices}) > 1:
            errors.append('hard_unit_split')


def validate_unit_placement(model, graph, analysis, hardware, assignment, *,
                            ingress_nodes=(), capability_facts=(), memory_bytes=None):
    """Rebuild safety, owner locations and events; never infer unknown as zero.

    ``memory_bytes`` contains resident lower bounds, not peak-memory evidence. A
    violated bound fails capacity; fitting even complete bounds remains unknown.
    """
    if not isinstance(hardware, Hardware):
        raise TypeError('hardware must be framework Hardware using cpu/xpu/communication')
    # Liveness is a read-only graph/metadata fact, not a planner-selected unit.
    from annc_partition.partition.scope.liveness import analyze_live_nodes

    devices = {d.id: d for d in hardware.devices}
    units = {u.key: u for u in analysis.units}
    node_units = {n: u.key for u in analysis.units for n in u.members}
    errors = []
    if set(assignment) != set(units):
        errors.append('unit_assignment_coverage')
    if len(node_units) != sum(len(u.members) for u in analysis.units):
        errors.append('unit_overlap')
    if len(units) != len(analysis.units):
        errors.append('unit_key_duplicate')
    if any(d not in devices for d in assignment.values()):
        errors.append('unknown_device')
    node_devices = {n: assignment[k] for n, k in node_units.items()
                    if n in graph.nodes and assignment.get(k) in devices}
    shared = set(shared_infrastructure_nodes(graph, model.meta_graph))
    live = analyze_live_nodes(graph, model.meta_graph)
    compute = set(live.live) - shared
    if set(node_units) != compute or any(not unit.members for unit in analysis.units):
        errors.append('unit_graph_coverage')
    _check_hard_units(graph, compute, node_devices, errors)
    if shared != set(analysis.shared):
        errors.append('shared_infrastructure_mismatch')
    # Independent raw-resource family derivation from original graph facts.
    resources = resource_owners(graph, shared, node_devices, devices)
    owners = _Components(graph.nodes)
    terminal_roots = {}
    for resource in resources:
        if len(resource['consumer_machines']) > 1:
            errors.append('raw_resource_cross_machine')
        for name in resource['family_nodes']:
            terminal_roots.setdefault(name, set()).add(resource['node'])
    for edge in graph.edges:
        if edge.source in shared and _raw_edge(graph, edge):
            owners.join((edge.source, edge.target))
    # A numerical join can be reached from independent state families. It does
    # not equate those families or let an ordinary consumer choose their owner.
    for name, roots in terminal_roots.items():
        if len(roots) == 1:
            owners.join((name, next(iter(roots))))
    # A read's explicit colocation anchors the whole raw family to that device.
    colocated = set()
    for n, node in graph.nodes.items():
        for anchor in node.colocated_with:
            if anchor in graph.nodes:
                owners.join((n, anchor))
                colocated.update((n, anchor))
    conflicting_owner_nodes = set()
    for component in owners.groups():
        locations = {node_devices[n] for n in component if n in node_devices}
        if len(locations) > 1:
            if component & colocated:
                errors.append('colocation_device_conflict')
            if component & shared:
                errors.append('shared_owner_device_conflict')
                conflicting_owner_nodes.update(component & shared)
        if len(locations) == 1:
            for n in component & shared:
                node_devices[n] = next(iter(locations))
    for name, roots in terminal_roots.items():
        if len(roots) < 2:
            continue
        locations = {node_devices[root] for root in roots if root in node_devices}
        if all(root in node_devices for root in roots) and len(locations) == 1:
            location = next(iter(locations))
            if name in node_devices and node_devices[name] != location:
                errors.append('shared_owner_device_conflict')
                conflicting_owner_nodes.add(name)
            else:
                node_devices[name] = location
        else:
            node_devices.pop(name, None)
    for name in conflicting_owner_nodes:
        node_devices.pop(name, None)
    unknown_resources = [resource for resource in resources
                         if resource['node'] not in node_devices]
    # Check persistent hard equalities independently of the cut solver.
    for fact in analysis.constraints:
        locations = {assignment[k] for k in fact.units if k in assignment}
        if fact.kind in {'same_device', 'same_partition'} and len(locations) > 1:
            errors.append(fact.kind + '_cut')
        if fact.kind == 'host_required' and locations != {hardware.host}:
            errors.append('host_required_cut')
    for n in ingress_nodes:
        if node_devices.get(n) != hardware.host:
            errors.append('request_ingress_cut')
    events, unresolved, unresolved_safety = set(), set(), set()
    checked_routes, unknown_dtype = 0, set()
    for edge in graph.edges:
        compute_incident = edge.source in node_units or edge.target in node_units
        if not compute_incident and not ({edge.source, edge.target} & shared):
            continue
        source, target = node_devices.get(edge.source), node_devices.get(edge.target)
        tensor = canonical_tensor(edge.tensor)
        if source is not None and target is not None:
            checked_routes += 1
            if hardware.route(source, target) is None:
                errors.append('deployment_unreachable')
            if source != target:
                if edge.control:
                    errors.append('control_crossing')
                else:
                    producer = graph.nodes[edge.source]
                    port = int(tensor.rsplit(':', 1)[1])
                    dtype = graph.output_dtype(edge.source, port)
                    consumer = graph.nodes[edge.target]
                    index = sum(not e.control and e.index < edge.index for e in graph.incoming(edge.target))
                    expected = consumer.input_dtypes[index] if index < len(consumer.input_dtypes) else None
                    state = _raw_edge(graph, edge)
                    numeric_ref_read = bool(dtype and dtype.endswith('_ref') and expected
                                            and expected not in {'resource', 'variant'}
                                            and not expected.endswith('_ref'))
                    if state or producer.category in {OpCategory.CONTROL_FLOW, OpCategory.SAVE_RESTORE}:
                        errors.append('nontransferable_crossing')
                    elif (producer.category in {OpCategory.CUSTOM, OpCategory.RESOURCE}
                          and not numeric_ref_read and not transferable_output(graph, edge)):
                        errors.append('nontransferable_crossing')
                    if dtype is None:
                        unknown_dtype.add(tensor)
                        unresolved_safety.add(tensor)
        else:
            unresolved_safety.add(tensor)
        if edge.control or not compute_incident:
            continue
        if source is None or target is None:
            unresolved.add(tensor)
        elif devices[source].machine_id != devices[target].machine_id:
            events.add((tensor, devices[target].machine_id))
    # Capability facts are explicit (op, type, supported, provenance), never hints.
    facts = {}
    for op, kind, supported, provenance in capability_facts:
        if provenance and isinstance(supported, bool):
            facts.setdefault((op, kind), set()).add(supported)
    conflicts = {key for key, evidence in facts.items() if len(evidence) > 1}
    if conflicts:
        errors.append('kernel_support_conflict')
    unknown_capabilities, denied = set(), set()
    for n in node_units:
        if n not in graph.nodes or n not in node_devices:
            continue
        key = (graph.nodes[n].op, devices[node_devices[n]].type)
        support = facts.get(key)
        if support is None:
            unknown_capabilities.add(key)
        elif False in support:
            denied.add(key)
    if denied:
        errors.append('kernel_support_denied')
    # Missing node demand is unknown, not an additive zero measurement.
    memory_bytes = memory_bytes or {}
    used = {}
    for n, amount in memory_bytes.items():
        if (n not in node_units or not isinstance(amount, (int, float)) or
                isinstance(amount, bool) or not isfinite(amount) or amount < 0):
            raise ValueError('memory demand requires owned node and finite nonnegative byte amount')
        if n in node_devices:
            d = node_devices[n]
            used[d] = used.get(d, 0) + amount
    scales = {'byte': 1, 'MB': 1e6, 'GB': 1e9, 'MiB': 2**20, 'GiB': 2**30}
    for d in set(node_devices[n] for n in node_units if n in node_devices):
        memory = devices[d].facts.get('memory') or {}
        # Select the framework hard fact before checking its value. Unknown
        # available memory cannot be replaced by a larger total capacity.
        available, capacity = memory.get('available'), memory.get('capacity')
        selected = (available if available and available['mode'] == 'hard'
                    else capacity if capacity and capacity['mode'] == 'hard'
                    else None)
        if (selected is not None and selected['value'] is not None
                and used.get(d, 0) > selected['value'] * scales[selected['unit']]):
            errors.append('memory_lower_bound_exceeded')
    n_complete = not unresolved and not (set(assignment) != set(units)
                                        or set(node_units) != compute
                                        or any(d not in devices for d in assignment.values()))
    route_objective = evaluate_route_objective(
        graph, hardware, node_devices, compute_nodes=node_units)
    if not n_complete:
        route_objective.update(n=None, g=None, complete=False,
                               scope='resolved_tensor_projection_only')
    if route_objective['complete'] and route_objective['n'] != len(events):
        errors.append('route_objective_mismatch')
    unresolved_safety.update(resource['node'] + ':0' for resource in unknown_resources)
    return {'structural_valid': not errors, 'errors': sorted(set(errors)),
            'n_complete': n_complete, 'n': len(events) if n_complete else None,
            'route_objective': route_objective,
            'known_event_lower_bound': len(events), 'events': sorted(events),
            'unresolved_owners': sorted(unresolved),
            'resource_owner_unknown_count': len(unknown_resources),
            'unresolved_safety': sorted(unresolved_safety),
            'safety_status': 'failed' if errors else 'unknown' if unresolved_safety else 'verified',
            'capability_status': 'failed' if denied or conflicts else 'unknown' if unknown_capabilities else 'verified',
            'unknown_capabilities': sorted(unknown_capabilities),
            'capacity_status': 'failed' if 'memory_lower_bound_exceeded' in errors else 'unknown',
            'boundary_dtype_unknown': sorted(unknown_dtype), 'checked_routes': checked_routes,
            'proof_scope': 'known_structural_constraints_only', 'deployable': False}
