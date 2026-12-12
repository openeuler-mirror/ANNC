"""Explicit machine/device fixtures for graph-pipeline tests.

All synthetic deployment devices are CPUs. Target labels describe graph roles;
placement comes exclusively from the rich Hardware facts below.
"""
from annc_partition.common.config import default_init_collections
from annc_partition.hardware import Hardware
from annc_partition.spec import DeviceGroupSpec, PartitionSpec, PartitionUnitSpec, TargetSpec
from annc_partition.reader.graph import GraphView, scope_index, shared_infrastructure_nodes, control_flow_regions


def target_spec(target_id, units=()):
    return TargetSpec(target_id, target_id, (DeviceGroupSpec(target_id, tuple(units)),))


def hardware_payload(target_ids=("cpu", "gpu", "npu"), host="cpu"):
    return {"schema_version": 1, "host_device_id": host,
            "cpu": {"value_source": "estimated", "devices": [
                {"id": name, "physical_node_id": name} for name in target_ids]},
            "xpu": {"value_source": "estimated", "devices": []},
            "communication": {"physical_nodes": [{"id": name} for name in target_ids],
                "links": [{"id": a+"-"+b, "endpoint_device_ids": [a,b], "directed": True}
                          for a in target_ids for b in target_ids if a != b]}}


def fixture_hardware(target_ids=("cpu", "gpu", "npu"), host="cpu"):
    return Hardware.from_payload(hardware_payload(target_ids, host))


def gpu_fixture_hardware():
    """Two-machine CPU/GPU facts for Scope heuristic and output tests."""
    return Hardware.from_payload({
        "schema_version": 1,
        "host_device_id": "cpu",
        "cpu": {"devices": [{"id": "cpu", "physical_node_id": "cpu"}]},
        "xpu": {"devices": [{"id": "gpu", "physical_node_id": "gpu", "kind": "gpu"}]},
        "communication": {
            "physical_nodes": [{"id": "cpu"}, {"id": "gpu"}],
            "links": [{"id": "cpu-gpu", "endpoint_device_ids": ["cpu", "gpu"], "directed": True}],
        },
    })


def fixture_bindings(plan, hardware=None):
    bindings = {}
    for target in plan.candidate.spec.targets:
        devices = {}
        for index, group in enumerate(target.devices):
            kind = "CPU" if hardware is None else next(
                item.type for item in hardware.devices if item.id == group.device_id
            ).upper()
            devices[group.device_id] = f"/device:{kind}:{index}"
        bindings[target.machine_id] = {
            "devices": devices,
            "generated_device_id": target.devices[0].device_id,
        }
    return bindings


def complete_spec(model, selections, host="cpu", tags=("serve",)):
    """Construct complete node ownership for a synthetic graph, including host inputs."""
    view = GraphView.from_graph_def(model.graph_def)
    scopes = scope_index(view)
    selected = set()
    for target_id, units in selections.items():
        if target_id == host:
            continue
        for unit in units:
            selected.update((unit.id,) if unit.kind == "node" else scopes.get(unit.id, ()))
    for region in control_flow_regions(view):
        if selected.intersection(region):
            selected.update(region)
    infrastructure = set(shared_infrastructure_nodes(view, model.meta_graph))
    host_units = tuple(PartitionUnitSpec("node", name)
                       for name in sorted(set(view.nodes) - selected - infrastructure))
    return PartitionSpec(model.sha256, tuple(target_spec(name, host_units if name == host else units)
                         for name, units in selections.items()), host, tags=tags,
                         infrastructure_init_collections=default_init_collections())


class FixedScopeSource:
    """Deterministic test source producing the same current spec as a manual config."""
    id = "fixed-scope"

    def __init__(self, scope):
        self.scope = scope

    def propose(self, model):
        return complete_spec(model, {"cpu": (), "gpu": (PartitionUnitSpec("scope", self.scope),)})


def rich_hardware_payload():
    return {
        'schema_version': 1, 'host_device_id': 'cpu-a',
        'cpu': {'value_source': 'measured', 'devices': [
            {'id': 'cpu-a', 'physical_node_id': 'machine-a'},
            {'id': 'cpu-b', 'physical_node_id': 'machine-b'}]},
        'xpu': {'value_source': 'estimated', 'devices': [
            {'id': 'gpu-b', 'physical_node_id': 'machine-b', 'kind': 'gpu'}]},
        'communication': {
            'physical_nodes': [{'id': 'machine-a'}, {'id': 'machine-b'}],
            'links': [
                {'id': 'ab', 'endpoint_device_ids': ['cpu-a', 'cpu-b'], 'directed': True},
                {'id': 'local', 'endpoint_device_ids': ['cpu-b', 'gpu-b'], 'directed': False}]},
    }
