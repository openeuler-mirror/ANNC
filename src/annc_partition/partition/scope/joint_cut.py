"""Conditional exact AC/BC/BG tensor cuts on a CPU-hub routing tree.

Variables are complete caller units, never nodes or dependency SCCs. The supplied
net projection minimizes (inter-machine events, CPU/GPU materializations), not
latency. One producer instance and reusable intermediate tensor copies are
assumed. No proof covers omitted nets, capabilities, capacity, or outer mode
search. Pure-hint execution anchors are conditions supplied by the caller.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from annc_partition.common.errors import PartitionSpecError
from annc_partition.hardware import Hardware
from .flow import TensorHyperedge, _add_arc, _keys, _levels, _maximum_flow


_BITS = {'AC': (0, 0), 'BC': (1, 0), 'BG': (1, 1)}
_PROOF = 'supplied_tensor_nets_fixed_devices_kinds_machines_and_equalities'
_TIE = 'residual_source_reachable_minimal_source_set'


@dataclass(frozen=True)
class JointCutResult:
    """Counts describe supplied nets; completeness is a caller assertion only.

    A conditional failure says nothing about other execution anchors, released
    soft equalities, or global deployment feasibility. Assignment uses actual
    hardware device IDs. Single-machine labels are BC/BG with N always zero.
    """

    assignment: Mapping[str, str]
    labels: Mapping[str, Literal['AC', 'BC', 'BG']]
    n: int | None
    g: int | None
    status: Literal['conditional_optimal', 'conditional_infeasible']
    objective_complete: bool = False
    proof_scope: str = _PROOF
    tie_break: str = _TIE

    @property
    def objective(self) -> tuple[int, int] | None:
        return None if self.n is None else (self.n, self.g)


def _topology(hardware):
    if not isinstance(hardware, Hardware):
        raise TypeError('hardware must be framework Hardware using cpu/xpu/communication')
    devices = {d.id: d for d in hardware.devices}
    host = devices.get(hardware.host)
    single = len(hardware.machines) == 1
    states = {}
    if host is not None and host.type == 'cpu' and all(d.machine_id for d in devices.values()):
        if single and len(devices) == 2:
            gpu = [d for d in devices.values() if d.type == 'gpu' and d.machine_id == host.machine_id]
            if len(gpu) == 1:
                states = {'BC': host.id, 'BG': gpu[0].id}
        elif len(hardware.machines) == 2 and len(devices) == 3:
            local = [d for d in devices.values() if d.machine_id == host.machine_id]
            remote = [d for d in devices.values() if d.machine_id != host.machine_id]
            cpu = [d for d in remote if d.type == 'cpu']
            gpu = [d for d in remote if d.type == 'gpu']
            if len(local) == 1 and len(cpu) == len(gpu) == 1 and cpu[0].machine_id == gpu[0].machine_id:
                states = {'AC': host.id, 'BC': cpu[0].id, 'BG': gpu[0].id}
    if states:
        links = {(states['BC'], states['BG']), (states['BG'], states['BC'])}
        if not single:
            links.update(((states['AC'], states['BC']), (states['BC'], states['AC'])))
        if {(a.id, b.id) for a in hardware.devices for b in hardware.devices if a != b and hardware.connected(a.id, b.id)} == links:
            return devices, states, single
    raise PartitionSpecError('unsupported_joint_topology: require bidirectional CPU/GPU or CPU-A/CPU-B/GPU-B tree routes')


def solve_joint_cut(
    variables: Iterable[str],
    hyperedges: Iterable[TensorHyperedge],
    hardware: Hardware,
    *,
    fixed_devices: Mapping[str, str] | None = None,
    fixed_machines: Mapping[str, str] | None = None,
    fixed_cpu: Iterable[str] = (),
    fixed_gpu: Iterable[str] = (),
    equalities: Iterable[Iterable[str]] = (),
    objective_complete: bool = False,
    incumbent: Mapping[str, str] | None = None,
) -> JointCutResult:
    """Jointly choose device and machine under the supplied round conditions.

    x=1 means machine B and g=1 means GPU; AC=(0,0), BC=(1,0), BG=(1,1).
    The hard x->g arc forbids (0,1), since source=0 and sink=1. Each unique
    tensor has x/g split gadgets of capacities K=T+1 and 1. G<=T makes KN+G
    lexicographic; every hard capacity exceeds the sum of finite capacities.
    Same-device equalities constrain both layers without replacing variables.

    A fully specified incumbent must satisfy this round's conditions. It is
    explicitly retained on equal (N,G); the residual tie alone does not preserve
    inherited scope placement. Malformed conditions raise; contradictory valid
    conditions return conditional_infeasible. Unknown external nets may be
    omitted for comparison, with objective_complete=False (the default).
    """
    devices, states, single = _topology(hardware)
    if not isinstance(objective_complete, bool):
        raise TypeError('objective_complete must be bool')
    original = _keys(variables, 'variables')
    keys = tuple(sorted(set(original)))
    if len(keys) != len(original):
        raise ValueError('variables must have unique keys')
    positions = {key: i for i, key in enumerate(keys)}

    def references(values, subject):
        result = tuple(sorted(set(_keys(values, subject))))
        if set(result) - positions.keys():
            raise ValueError(f'{subject} references unknown variables')
        return result

    def conditions(value, subject, allowed):
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError(f'{subject} must be a mapping')
        references(value, subject)
        result = dict(value)
        if any(not isinstance(v, str) or v not in allowed for v in result.values()):
            raise ValueError(f'{subject} contains an unknown location')
        return result

    fixed = conditions(fixed_devices, 'fixed_devices', devices)
    machines = conditions(fixed_machines, 'fixed_machines', {d.machine_id for d in devices.values()})
    cpu = references(fixed_cpu, 'fixed_cpu')
    gpu = references(fixed_gpu, 'fixed_gpu')
    if isinstance(equalities, (str, bytes)):
        raise TypeError('equalities must contain key groups')
    groups = tuple(sorted({references(group, 'equalities') for group in equalities}))
    tensors = {}
    for edge in hyperedges:
        if not isinstance(edge, TensorHyperedge):
            raise TypeError('hyperedges must contain TensorHyperedge values')
        tensors.setdefault(edge.tensor, set()).update(references(edge.pins, 'pins'))
    labels_for_device = {device: label for label, device in states.items()}

    def objective(assignment):
        return tuple(sum(len({_BITS[labels_for_device[assignment[k]]][layer] for k in pins}) > 1
                         for pins in tensors.values()) for layer in (0, 1))

    baseline = conditions(incumbent, 'incumbent', devices) if incumbent is not None else None
    if baseline is not None:
        if (set(baseline) != set(keys) or any(baseline[k] != v for k, v in fixed.items())
                or any(devices[baseline[k]].machine_id != v for k, v in machines.items())
                or any(devices[baseline[k]].type != 'cpu' for k in cpu)
                or any(devices[baseline[k]].type != 'gpu' for k in gpu)
                or any(len({baseline[k] for k in group}) > 1 for group in groups)):
            raise ValueError('incumbent must be complete and satisfy all supplied conditions')

    count, width = len(tensors), len(keys)
    weight = count + 1
    hard = (weight + 1) * count + 1
    source = 2 * width + 4 * count
    sink = source + 1
    network = [[] for _ in range(sink + 1)]

    def pin(key, layer):
        return positions[key] + layer * width

    def anchor(key, layer, value):
        vertex = pin(key, layer)
        _add_arc(network, vertex if value else source, sink if value else vertex, hard)

    for offset, tensor in enumerate(sorted(tensors)):
        for layer, capacity in ((0, weight), (1, 1)):
            a = 2 * width + 4 * offset + 2 * layer
            b = a + 1
            _add_arc(network, a, b, capacity)
            for key in sorted(tensors[tensor]):
                _add_arc(network, pin(key, layer), a, hard)
                _add_arc(network, b, pin(key, layer), hard)
    for key in keys:
        _add_arc(network, pin(key, 0), pin(key, 1), hard)
        if single:
            anchor(key, 0, 1)
    for key, device in sorted(fixed.items()):
        for layer, value in enumerate(_BITS[labels_for_device[device]]):
            anchor(key, layer, value)
    for key, machine in sorted(machines.items()):
        anchor(key, 0, int(single or machine != devices[states['AC']].machine_id))
    for key in cpu:
        anchor(key, 1, 0)
    for key in gpu:
        anchor(key, 1, 1)
    for group in groups:
        for key in group[1:]:
            for layer in (0, 1):
                _add_arc(network, pin(group[0], layer), pin(key, layer), hard)
                _add_arc(network, pin(key, layer), pin(group[0], layer), hard)
    flow = _maximum_flow(network, source, sink, hard)
    if flow >= hard:
        return JointCutResult(MappingProxyType({}), MappingProxyType({}), None, None,
                              'conditional_infeasible', objective_complete)
    reachable = _levels(network, source)
    labels_for_bits = {bits: label for label, bits in _BITS.items()}
    labels = {key: labels_for_bits[tuple(int(reachable[pin(key, layer)] < 0)
                                       for layer in (0, 1))] for key in keys}
    assignment = {key: states[labels[key]] for key in keys}
    n, g = objective(assignment)
    tie = _TIE
    if baseline is not None and objective(baseline) == (n, g):
        assignment = baseline
        labels = {key: labels_for_device[assignment[key]] for key in keys}
        tie = 'validated_incumbent_on_equal_objective'
    return JointCutResult(MappingProxyType(assignment), MappingProxyType(labels), n, g,
                          'conditional_optimal', objective_complete, tie_break=tie)
