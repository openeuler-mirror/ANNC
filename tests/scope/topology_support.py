"""Synthetic directed topology and memory lower bounds shared by scope tests."""
from annc_partition.hardware import Hardware


def topology(memory=None, links=True, gpu=True, host_gpu=False):
    def device(name, machine, kind=None):
        result = {'id': name, 'physical_node_id': machine}
        if kind is not None:
            result['kind'] = kind
        if memory is not None:
            result['memory'] = {'available': {
                'value': memory, 'unit': 'MB', 'mode': 'hard', 'on_unknown': 'reject'}}
        return result
    xpus = []
    if gpu:
        xpus.append(device('gpu1', 'm1', 'gpu'))
        if host_gpu:
            xpus.append(device('gpu2', 'm0', 'gpu'))
    pairs = [('cpu0', 'cpu1'), ('cpu1', 'cpu0')]
    if gpu:
        pairs += [('cpu1', 'gpu1'), ('gpu1', 'cpu1')]
    return Hardware.from_payload({
        'schema_version': 1, 'host_device_id': 'cpu0',
        'cpu': {'value_source': 'estimated',
                'devices': [device('cpu0', 'm0'), device('cpu1', 'm1')]},
        'xpu': {'value_source': 'estimated', 'devices': xpus},
        'communication': {'physical_nodes': [{'id': 'm0'}, {'id': 'm1'}],
                          'links': [{'id': a + '-' + b, 'endpoint_device_ids': [a, b],
                                     'directed': True} for a, b in pairs] if links else []}})
