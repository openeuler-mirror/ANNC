"""Scope planning from hard units to device assignments and standard specs.

Modes are bounded, deterministic experimental decisions. Hints never become
kernel support claims, hard-unit membership, or permanent soft-group endpoints.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

from annc_partition.common.errors import PartitionSpecError, PartitionResolveError
from annc_partition.reader.graph import GraphView
from annc_partition.spec.interface import ExplicitInterfaceSpec
from annc_partition.partition.scope.unit_placement import validate_unit_placement, canonical_tensor
from .affinity import OpAffinity
from .analysis import analyze_hard_units
from .coarsening import coarsen_units
from .joint_cut import solve_joint_cut
from .constraints import bind_shared_devices
from .graph_algorithms import UnionGroups
from .placement import PlacementPlan, PlannedPartition
from .tensor_nets import build_tensor_nets
from annc_partition.hardware import Hardware


@dataclass(frozen=True)
class ScopePlanningResult:
    analysis: object
    forest: object
    assignment: dict[str, str]
    n: int | None
    validation: dict
    trace: tuple[dict, ...]
    ingress: object = None
    export_status: str = 'not_checked'
    deployable: bool = False


class ScopePlanningError(PartitionSpecError):
    """A bounded search outcome with reviewable diagnostics, never a proof of infeasibility."""

    def __init__(self, message, *, status, trace):
        super().__init__(message)
        self.status = status
        self.trace = tuple(trace)


def _regions(analysis):
    keys = [u.key for u in analysis.units]
    groups = UnionGroups(keys)
    for fact in analysis.constraints:
        if fact.kind not in {'same_device', 'same_partition', 'host_required'}:
            raise PartitionSpecError(f'unsupported_constraint: {fact.kind}')
        if any(k not in groups.parent for k in fact.units):
            raise PartitionSpecError('constraint references missing unit')
        groups.join(fact.units)
    roots = {}
    for key in sorted(keys):
        roots.setdefault(groups.find(key), []).append(key)
    return tuple(tuple(v) for _, v in sorted(roots.items()))


def _topology(hardware):
    devices = {d.id: d for d in hardware.devices}
    host = devices[hardware.host]
    if any(not device.machine_id for device in devices.values()):
        raise PartitionSpecError('unsupported_topology: Scope requires physical_node_id for every device')
    if len(hardware.machines) == 1 and len(devices) == 2 and {d.type for d in devices.values()} == {'cpu', 'gpu'}:
        return devices, host.machine_id, host.machine_id
    if len(hardware.machines) == 2 and len(devices) == 3:
        remote = {d.machine_id for d in devices.values()} - {host.machine_id}
        if (host.type == 'cpu' and sum(d.machine_id == host.machine_id for d in devices.values()) == 1
                and {d.type for d in devices.values() if d.machine_id in remote} == {'cpu', 'gpu'}):
            return devices, host.machine_id, next(iter(remote))
    raise PartitionSpecError('unsupported_topology: require single CPU+GPU or CPU-entry A and CPU+GPU B')


def _execution_conditions(analysis, regions, required, budget, unknown_policy, capability_facts, devices):
    """Pure hints are round conditions; no-hint regions remain joint variables."""
    units = {u.key: u for u in analysis.units}
    support = {}
    for op, kind, value, provenance in capability_facts:
        if not provenance or not isinstance(value, bool) or kind not in {'cpu', 'gpu'}:
            raise ValueError('capability facts require op, cpu/gpu, boolean and provenance')
        if (op, kind) in support and support[op, kind] != value:
            raise ValueError('conflicting capability facts')
        support[op, kind] = value
    available_types = {d.type for d in devices.values()}
    options, base, reasons = {}, {}, {}
    for members in regions:
        root = members[0]
        ops = {op for key in members for _, op, _ in units[key].hint_evidence}
        allowed = tuple(kind for kind in ('cpu', 'gpu') if kind in available_types
                        and not any(support.get((op, kind)) is False for op in ops))
        if set(members) & required:
            allowed = tuple(kind for kind in allowed if kind == 'cpu')
        if not allowed:
            return (), {}, {'unsupported_region': root}
        evidence = {hint for key in members for _, _, hint in units[key].hint_evidence
                    if hint != 'neutral'}
        if len(allowed) == 1:
            chosen, reason = allowed[0], 'hard_device_domain'
        elif len(evidence) == 1:
            chosen, reason = next(iter(evidence)), 'own_unanimous_hint_condition'
        elif evidence:
            chosen = 'cpu' if unknown_policy == 'cpu_first' else 'gpu'
            reason = 'mixed_hint_condition_' + unknown_policy
        else:
            chosen, reason = None, 'no_hint_joint_device_variable'
        base[root], options[root], reasons[root] = chosen, allowed, reason
    # Reconsider one complete equality region after rejected hint conditions.
    # Neutral units never get fixed en masse by cpu_first or gpu_first.
    candidates = [base]
    for root in sorted(base):
        if len(options[root]) > 1 and base[root] is not None:
            candidates.append({**base, root: None})
    return tuple(candidates[:budget]), options, {
        'mode_sources': reasons, 'available_candidate_count': len(candidates),
        'attempted_candidate_count': 0, 'mode_space_exhaustive': False,
        'budget_truncated': budget < len(candidates),
        'search_policy': 'hint_conditions_then_bounded_whole_region_release_on_rejection',
        'unknown_policy_scope': 'mixed_hint_conditions_and_unconstrained_seed_ties_only',
        'no_hint_device_variables': sum(base[m[0]] is None for m in regions)}


def _compatible(assignment, fixed, cpu, gpu, equalities, devices, machines):
    return bool(assignment) and (
        all(assignment.get(k) == v for k, v in fixed.items())
        and all(devices[assignment[k]].type == 'cpu' for k in cpu)
        and all(devices[assignment[k]].type == 'gpu' for k in gpu)
        and all(devices[assignment[k]].machine_id == v for k, v in machines.items())
        and all(len({assignment[k] for k in group}) <= 1 for group in equalities))


def _placement(analysis, hardware, assignment, ingress):
    """Aggregate complete hard-unit ownership into one target per machine."""
    unit_keys = {unit.key for unit in analysis.units}
    if set(assignment) != unit_keys:
        raise PartitionSpecError('partition_spec_unsupported: assignment does not cover hard units exactly')
    device_ids = {device.id for device in hardware.devices}
    if any(device not in device_ids for device in assignment.values()):
        raise PartitionSpecError('partition_spec_unsupported: assignment references an unknown device')
    devices = {device.id: device for device in hardware.devices}
    host_machine = devices[hardware.host].machine_id
    used_machines = {devices[device].machine_id for device in assignment.values()}
    ordered_machines = [host_machine, *sorted(used_machines - {host_machine})]
    by_machine = {
        machine: tuple(sorted(unit.key for unit in analysis.units
                              if devices[assignment[unit.key]].machine_id == machine))
        for machine in ordered_machines
    }
    by_machine = {machine: keys for machine, keys in by_machine.items() if keys}
    parts = []
    for index, (machine, keys) in enumerate(by_machine.items()):
        node_devices = [(name, assignment[unit.key])
            for unit in analysis.units if unit.key in keys for name in unit.members]
        if machine == host_machine:
            node_devices.extend((name, hardware.host) for name in analysis.inactive_nodes)
        node_devices = tuple(sorted(node_devices))
        members = tuple(name for name, _ in node_devices)
        parts.append(PlannedPartition(f'part_{index:03d}', machine, keys, members, node_devices))
    parts = tuple(parts)
    if not parts:
        raise PartitionSpecError('partition_spec_unsupported: no machine owns compute units')
    hosts = [part.id for part in parts if part.machine_id == host_machine]
    if not hosts:
        raise PartitionSpecError('partition_spec_unsupported: no target occupies declared host')
    return PlacementPlan(parts, hosts[0], ingress=ingress)


def _request_work(graph, inputs):
    """Follow request tensor provenance through port-preserving aliases."""
    seen, actual, pending = set(), set(), list(inputs)
    neutral = {'Placeholder', 'PlaceholderWithDefault', 'Const', 'NoOp'}
    while pending:
        tensor = canonical_tensor(pending.pop())
        if tensor in seen:
            continue
        seen.add(tensor)
        source = tensor.rsplit(':', 1)[0]
        for edge in graph.outgoing(source):
            if edge.control or canonical_tensor(edge.tensor) != tensor:
                continue
            node = graph.nodes[edge.target]
            if node.op in {'Identity', 'IdentityN', 'StopGradient'}:
                data = sorted((e for e in graph.incoming(node.name) if not e.control),
                              key=lambda e: e.index)
                port = data.index(edge) if node.op == 'IdentityN' else 0
                pending.append(f'{node.name}:{port}')
            else:
                if node.op not in neutral:
                    actual.add(node.name)
                pending.extend(e.tensor for e in graph.outgoing(node.name) if not e.control)
    return actual


def plan_scope(model, hardware, policy=None, *, use_coarsening=True,
                          coarsening_order='deepest_first', mode_budget=8,
                          unknown_policy='cpu_first', capability_facts=(), memory_bytes=None,
                          custom_ops=None, interface=None):
    """Produce fine-unit static candidates with explicit conditional proof bounds."""
    if interface is not None and not isinstance(interface, ExplicitInterfaceSpec):
        raise PartitionSpecError('Scope interface must be an ExplicitInterfaceSpec declaration')
    if isinstance(mode_budget, bool) or not isinstance(mode_budget, int) or mode_budget < 1:
        raise ValueError('mode_budget must be a positive integer')
    if unknown_policy not in {'cpu_first', 'gpu_first'}:
        raise ValueError('unknown_policy must be cpu_first or gpu_first')
    capability_facts = tuple(capability_facts)
    if not isinstance(hardware, Hardware):
        raise PartitionSpecError('Scope requires framework Hardware')
    devices, a_machine, b_machine = _topology(hardware)
    two_machine = a_machine != b_machine
    graph = GraphView.from_graph_def(model.graph_def, label=model.path, custom_ops=custom_ops)
    started = perf_counter()
    analysis = bind_shared_devices(analyze_hard_units(model, policy or OpAffinity.load(), graph), graph)
    forest = coarsen_units(analysis, order=coarsening_order)
    if tuple(forest.expand()) != analysis.units:
        raise PartitionSpecError('soft_group_expansion_changed_original_units')
    trace = [{'phase': 'analysis', 'base_scope_count': analysis.base_scope_count, 'unit_count': len(analysis.units),
              'coarse_group_count': len(forest.groups), 'merge_count': len(forest.merges),
              'seconds': perf_counter() - started, 'use_coarsening': use_coarsening,
              'coarsening_order': coarsening_order}]
    units = {u.key: u for u in analysis.units}
    if not units:
        raise PartitionSpecError('no_compatible_candidate: no active compute units')
    regions = _regions(analysis)
    required = {k for c in analysis.constraints if c.kind == 'host_required' for k in c.units}
    from .request import request_inputs, entry_prefix
    # Request anchoring is required for a distributed plan.  Library callers
    # may also use a single-machine graph as a static placement probe without
    # a public Placeholder; such graphs have no ingress prefix to constrain.
    has_request_declaration = interface is not None or any(
        node.op == 'Placeholder' for node in graph.nodes.values())
    inputs = request_inputs(graph, analysis.shared, model.meta_graph, interface) \
        if two_machine or has_request_declaration else ()
    request_prefix, _ = entry_prefix(graph, inputs, analysis.shared) if inputs else (set(), set())
    owner = {n: k for k, u in units.items() for n in u.members}
    if not request_prefix <= owner.keys():
        raise PartitionSpecError('request processing frontier is not owned by compute units')
    # Keep the complete equality region containing the request prefix on the
    # host for both single-machine and distributed plans.  Ingress is a
    # communication-side object only when there is a second machine.
    selected_units = {owner[n] for n in request_prefix}
    for members in regions:
        if selected_units & set(members):
            required.update(members)
    ingress = None
    if two_machine:
        from .ingress import RequestIngress
        ingress = RequestIngress(tuple(inputs),
            tuple(sorted(n for k in required for n in units[k].members)), hardware.host)
    nets, unresolved_nets = build_tensor_nets(graph, analysis)
    conditions, options, mode_report = _execution_conditions(
        analysis, regions, required, mode_budget, unknown_policy, capability_facts, devices)
    policy_record = {'phase': 'mode_policy', 'mode_budget': mode_budget,
                     'unknown_policy': unknown_policy,
                     'capability_evidence': 'explicit_facts_only', **mode_report,
                     'unresolved_tensor_count': len(unresolved_nets),
                     'objective_policy': 'lexicographic_network_then_cpu_gpu_route_events',
                     'tie_break': 'retain_valid_incumbent_on_equal_objective',
                     'search_granularity': 'complete_original_units',
                     'region_cycles': 'allowed_without_penalty'}
    policy_record['execution_budget_truncated'] = mode_report.get('budget_truncated', False)
    trace.append(policy_record)
    region_of = {k: members[0] for members in regions for k in members}
    hard_eq = tuple(m for m in regions if len(m) > 1)
    coarse_eq = tuple(g.units for g in forest.groups if len(g.units) > 1)
    device_for = {(d.machine_id, d.type): d.id for d in devices.values()}
    fixed = {k: hardware.host for k in required}
    actual = _request_work(graph, inputs)
    work_regions = tuple(m for m in regions if not set(m) & required
                         and any(set(units[k].members) & actual for k in m))
    candidates = []
    incumbent = None
    supplied_tensors = {net.tensor for net in nets}

    def checked(assignment, objective, *, index, phase, soft_equalities=0,
                status='candidate', seconds=0, **details):
        """Real graph checks admit candidates, independently of quotient DAGs."""
        nonlocal incumbent
        record = {'phase': phase, 'mode_index': index, 'status': status,
                  'conditional_objective': objective[0] if objective else None,
                  'conditional_gpu_events': objective[1] if objective else None,
                  'objective_complete': not unresolved_nets, 'seconds': seconds,
                  'soft_equalities': soft_equalities,
                  'soft_mode_endpoints_cleared': phase != 'coarse_solve', **details}
        if not assignment:
            trace.append(record)
            return None
        check = validate_unit_placement(model, graph, analysis, hardware, assignment,
            ingress_nodes=tuple(sorted(request_prefix)),
            capability_facts=capability_facts, memory_bytes=memory_bytes)
        routed = check['route_objective']
        independent = tuple(sum(event[0] in supplied_tensors for event in routed[field])
                            for field in ('network_events', 'gpu_events'))
        match = objective == independent
        check['comparison_projection'] = {
            'tensor_count': len(supplied_tensors), 'known_n': independent[0],
            'known_g': independent[1],
            'complete': not unresolved_nets and routed['complete'],
            'scope': 'fixed_supplied_resolved_tensor_nets'}
        check['solver_objective_matches_independent_routes'] = match
        check['solver_objective_matches_independent_n'] = (
            objective[0] == check['n'] if check['n_complete'] and not unresolved_nets else None)
        if not match:
            check['errors'] = sorted(set((*check['errors'], 'solver_objective_mismatch')))
            check['structural_valid'] = False
        if two_machine:
            work_b = any(devices[assignment[k]].machine_id == b_machine
                         for members in work_regions for k in members)
            check['request_downstream_work_on_b'] = work_b
            if not work_b:
                check['errors'] = sorted(set((*check['errors'], 'request_no_substantive_work_on_b')))
                check['structural_valid'] = False
        check['fixed_b_witness'] = details.get('b_witness')
        check['execution_conditions'] = details.get('execution_conditions', {})
        record.update(validation_errors=check['errors'], n=check['n'],
                      known_n=independent[0], known_g=independent[1])
        if check['structural_valid']:
            record['accepted'] = True
            candidate = (independent, index, dict(assignment), check, phase)
            candidates.append(candidate)
            if (incumbent is None or independent < incumbent[0]
                    or independent == incumbent[0] and assignment == incumbent[2]
                    and phase == 'fine_solve'):
                # A finer certificate may be attached without changing the
                # inherited same-objective mapping.
                incumbent = candidate
        trace.append(record)
        return check

    def solve(condition, *, coarse, index, witness=None, seed=None):
        cpu = {k for k in units if condition[region_of[k]] == 'cpu'}
        gpu = {k for k in units if condition[region_of[k]] == 'gpu'}
        equalities = (*hard_eq, *(coarse_eq if coarse else ()))
        machines = {witness: b_machine} if witness is not None else {}
        baseline = seed
        if baseline is None and incumbent is not None:
            baseline = incumbent[2]
        if baseline is not None and not _compatible(
                baseline, fixed, cpu, gpu, equalities, devices, machines):
            baseline = None
        tick = perf_counter()
        try:
            cut = solve_joint_cut(units, nets, hardware, fixed_devices=fixed,
                fixed_machines=machines, fixed_cpu=cpu, fixed_gpu=gpu,
                equalities=equalities, objective_complete=not unresolved_nets,
                incumbent=baseline)
        except PartitionSpecError as exc:
            checked({}, None, index=index, phase='coarse_solve' if coarse else 'fine_solve',
                    status='unsupported_route_topology', validation_errors=['deployment_unreachable'],
                    reason=str(exc), soft_equalities=len(coarse_eq) if coarse else 0)
            return None
        check = checked(dict(cut.assignment), cut.objective, index=index,
            phase='coarse_solve' if coarse else 'fine_solve', status=cut.status,
            seconds=perf_counter() - tick,
            soft_equalities=len(coarse_eq) if coarse else 0,
            b_witness=witness, tie_break=cut.tie_break,
            execution_conditions={root: kind for root, kind in sorted(condition.items())
                                  if kind is not None})
        return cut, check

    # A stage-three direction supplies a complete seed, not new hard endpoints.
    if conditions and use_coarsening:
        base = conditions[0]
        directions = {k: g.direction for g in forest.groups for k in g.units}
        seed = {}
        for members in regions:
            root = members[0]
            direction = base[root]
            group_directions = {directions[k] for k in members} - {None}
            if direction is None:
                direction = (next(iter(group_directions)) if len(group_directions) == 1
                             else 'cpu' if unknown_policy == 'cpu_first' else 'gpu')
            if direction not in options[root]:
                direction = options[root][0]
            machine = b_machine if direction == 'gpu' else a_machine
            for k in members:
                seed[k] = device_for[machine, direction]
        if two_machine and not any(devices[seed[k]].machine_id == b_machine
                                   for members in work_regions for k in members):
            if work_regions:
                for k in work_regions[0]:
                    seed[k] = device_for[b_machine, devices[seed[k]].type]
        cpu = {k for k in units if base[region_of[k]] == 'cpu'}
        gpu = {k for k in units if base[region_of[k]] == 'gpu'}
        seed_ok = _compatible(seed, fixed, cpu, gpu, hard_eq, devices, {})
        if seed_ok:
            objective = tuple(sum(len({(devices[seed[k]].machine_id if layer == 0
                                        else devices[seed[k]].type == 'gpu')
                                       for k in net.pins}) > 1 for net in nets)
                              for layer in (0, 1))
            checked(seed, objective, index=0, phase='coarse_candidate')
        solve(base, coarse=True, index=0,
              seed=seed if seed_ok and incumbent is not None else None)

    witness_reports = {}
    for index, condition in enumerate(conditions):
        policy_record['attempted_candidate_count'] += 1
        solve(condition, coarse=False, index=index)
        # A free all-A relaxation is not proof that B request work is infeasible.
        gpu_work = any(condition[region_of[k]] == 'gpu'
                       for members in work_regions for k in members)
        witness_report = {'available': len(work_regions), 'attempted': 0,
                          'truncated': False, 'selected': None}
        if two_machine and not gpu_work:
            for members in work_regions[:mode_budget]:
                witness_report['attempted'] += 1
                solve(condition, coarse=False, index=index, witness=members[0])
            witness_report['truncated'] = len(work_regions) > witness_report['attempted']
        witness_reports[index] = witness_report
        policy_record['budget_truncated'] |= witness_report['truncated']
        if incumbent is not None:
            break
    if not candidates:
        solver_attempts = [row for row in trace
                           if row.get('phase') in {'coarse_solve', 'fine_solve'}]
        if solver_attempts and all(row.get('status') == 'unsupported_route_topology'
                                   for row in solver_attempts):
            raise ScopePlanningError(
                'unsupported_route_topology: Scope joint cut requires a bidirectional CPU-A/CPU-B/GPU-B tree; remove extra direct links or use a supported tree',
                status='unsupported_route_topology', trace=trace)
        status = 'unsupported_capability_domain' if not conditions else 'unknown_budget_exhausted'
        raise ScopePlanningError(
            'no_compatible_candidate: bounded region conditions found no structurally valid mapping; global infeasibility unproven',
            status=status, trace=trace)
    objective, index, assignment, check, selected_phase = incumbent
    check['objective_scope'] = ('complete_original_tensor_routes' if check['comparison_projection']['complete']
                                else 'resolved_tensor_projection_only')
    witness = check.pop('fixed_b_witness', None)
    witness_report = witness_reports.get(index, {'available': len(work_regions),
        'attempted': 0, 'truncated': False, 'selected': None})
    witness_report['selected'] = witness
    check['b_witness_search'] = witness_report
    complete = check['comparison_projection']['complete']
    check['conditional_optimality'] = (
        'incomplete_objective' if not complete else
        'validated_incumbent' if selected_phase != 'fine_solve' else
        'conditional_optimal_for_fixed_b_witness' if witness is not None else
        'conditional_optimal')
    check['round_proof_scope'] = 'supplied_tensor_nets_execution_conditions_and_enumerated_b_witnesses_only'
    check['postcheck_constraints_in_optimality_proof'] = False
    rejected = sum(bool(set(row.get('validation_errors', ()))
                        - {'request_no_substantive_work_on_b'})
                   for row in trace if row['phase'] == 'fine_solve'
                   and row['mode_index'] == index)
    check['postcheck_rejection_count'] = rejected
    check['round_optimality'] = (
        'unproven_witness_budget' if witness_report['truncated'] else
        'unproven_validation_rejections' if rejected else
        'incomplete_objective' if not complete else
        'conditional_optimal' if selected_phase == 'fine_solve' else 'unproven')
    check['mode_index'] = index
    check['all_mode_optimality'] = 'unproven'
    check['region_cycles_allowed'] = True
    try:
        _checked_partition_spec(model, graph, analysis, hardware, assignment, ingress,
                                custom_ops=custom_ops, interface=interface)
        export_status = 'partition_spec_candidate'
    except PartitionSpecError:
        export_status = 'partition_spec_unsupported'
    trace.append({'phase': 'selection', 'mode_index': index, 'conditional_objective': objective[0],
                  'conditional_gpu_events': objective[1], 'selected_phase': selected_phase,
                  'n': check['n'], 'export_status': export_status,
                  'split_coarse_group_count': sum(len({devices[assignment[k]].machine_id for k in g.units}) > 1 for g in forest.groups),
                  'split_coarse_groups': [g.key for g in forest.groups if len({devices[assignment[k]].machine_id for k in g.units}) > 1],
                  'device_unit_counts': {d: sum(v == d for v in assignment.values()) for d in devices}})
    return ScopePlanningResult(analysis, forest, assignment, check['n'], check, tuple(trace), ingress, export_status)


def _checked_partition_spec(model, graph, analysis, hardware, assignment, ingress, *,
                            custom_ops=None, interface=None):
    """Require both the existing target representation and independent replay."""
    from .specification import _to_partition_spec
    from annc_partition.partition.partition import PartitionSpecResolver
    from annc_partition.validate.validator import PartitionValidator
    try:
        placement = _placement(analysis, hardware, assignment, ingress)
        spec = _to_partition_spec(model, graph, analysis, placement)
        if interface is not None:
            spec = replace(spec, interface=interface)
        resolver = PartitionSpecResolver(model, hardware, custom_ops=custom_ops)
        candidate = resolver.resolve(spec)
        _verify_partition_replay(placement, analysis, candidate)
        report = PartitionValidator().validate(candidate, resolver.view, model.graph_def,
                                                model.meta_graph, hardware=hardware)
        if report.errors:
            codes = ','.join(sorted({e.code for e in report.errors}))
            raise PartitionSpecError('partition_spec_unsupported: ' + codes)
        return spec
    except (PartitionSpecError, PartitionResolveError) as exc:
        if str(exc).startswith('partition_spec_unsupported:'):
            raise
        raise PartitionSpecError('partition_spec_unsupported: ' + str(exc)) from exc



def _verify_partition_replay(placement, analysis, candidate):
    """Reject projections that change target, machine or local device ownership."""
    expected = {part.id: set(part.members) for part in placement.partitions}
    actual = {side.id: set(side.nodes) for side in candidate.sides}
    ignored = set(candidate.shared_infrastructure_nodes)
    actual = {target: nodes - ignored for target, nodes in actual.items()}
    if actual != expected:
        raise PartitionSpecError('partition_spec_unsupported: generated device groups change ownership')
    expected_machines = {part.id: part.machine_id for part in placement.partitions}
    if dict(candidate.target_machines) != expected_machines:
        raise PartitionSpecError('partition_spec_unsupported: generated target machine mapping changed')
    expected_devices = {name: device for part in placement.partitions
                        for name, device in part.node_devices}
    actual_devices = dict(candidate.node_devices)
    if actual_devices != expected_devices:
        raise PartitionSpecError('partition_spec_unsupported: generated node device mapping changed')

def generate_scope_spec(model, hardware, policy=None, *, custom_ops=None, interface=None, **options):
    """Emit one machine target with explicit device-group ownership."""
    result = plan_scope(model, hardware, policy, custom_ops=custom_ops,
                        interface=interface, **options)
    if not result.validation['structural_valid']:
        raise PartitionSpecError('invalid_four_stage_candidate')
    graph = GraphView.from_graph_def(model.graph_def, label=model.path, custom_ops=custom_ops)
    spec = _checked_partition_spec(model, graph, result.analysis, hardware, result.assignment,
                                   result.ingress, custom_ops=custom_ops,
                                   interface=interface)
    return replace(spec, origin=tuple(sorted({'kind': 'heuristic', 'id': 'scope-four-stage',
                   'planning': {'deployable': False, 'kernel_support': result.validation['capability_status'],
                                'proof_scope': result.validation['objective_scope']}}.items())))
