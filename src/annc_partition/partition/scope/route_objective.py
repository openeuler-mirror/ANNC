"""Count materialized tensor routes independently of region-cut objectives.

A tensor has one producer device. Its consumers share the union of directed
route edges, so fanout reuses a network trunk or a CPU/GPU hop exactly once.
Unknown owners or unreachable consumers leave the full objective unknown.
"""
from __future__ import annotations


def _canonical_tensor(tensor):
    name, separator, port = tensor.rpartition(':')
    return f'{name}:{int(port)}' if separator and port.isdigit() else f'{tensor}:0'


def evaluate_route_objective(graph, hardware, node_devices, *, compute_nodes=None):
    """Materialize original data routes, returning exact or known N/G counts.

    Only data edges incident to ``compute_nodes`` count when supplied. Control
    safety and ownership are checked by the caller, never inferred here. N is
    the number of distinct (tensor, directed cross-machine hop) events; G counts
    corresponding same-machine CPU/GPU hops. The supported CPU-chain topologies
    have unique tree paths, including reverse paths. No solver facts are used.
    """
    devices = {device.id: device for device in hardware.devices}
    compute = set(compute_nodes) if compute_nodes is not None else None
    events, network, gpu = set(), set(), set()
    unresolved_owners, unresolved_routes = set(), set()
    for edge in graph.edges:
        if edge.control or (compute is not None and
                            edge.source not in compute and edge.target not in compute):
            continue
        tensor = _canonical_tensor(edge.tensor)
        source, target = node_devices.get(edge.source), node_devices.get(edge.target)
        if source not in devices or target not in devices:
            unresolved_owners.add(tensor)
            continue
        route = hardware.route(source, target)
        if route is None:
            unresolved_routes.add((tensor, source, target))
            continue
        for left, right in zip(route, route[1:]):
            event = (tensor, left, right)
            events.add(event)
            if devices[left].machine_id != devices[right].machine_id:
                network.add(event)
            elif {devices[left].type, devices[right].type} == {'cpu', 'gpu'}:
                gpu.add(event)
    complete = not unresolved_owners and not unresolved_routes
    unresolved = unresolved_owners | {tensor for tensor, _, _ in unresolved_routes}
    return {'n': len(network) if complete else None,
            'g': len(gpu) if complete else None,
            'known_n': len(network), 'known_g': len(gpu), 'complete': complete,
            'unresolved': sorted(unresolved),
            'unresolved_owners': sorted(unresolved_owners),
            'unresolved_routes': sorted(unresolved_routes),
            'events': sorted(events), 'network_events': sorted(network),
            'gpu_events': sorted(gpu),
            'scope': 'complete_original_tensor_routes' if complete else 'resolved_tensor_projection_only'}
