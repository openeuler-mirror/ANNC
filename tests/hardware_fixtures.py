"""Standalone payloads for the rich Hardware contract tests."""


def rich_hardware_payload():
    return {
        "schema_version": 1,
        "host_device_id": "cpu-a",
        "cpu": {
            "value_source": "measured",
            "devices": [
                {"id": "cpu-a", "physical_node_id": "machine-a"},
                {"id": "cpu-b", "physical_node_id": "machine-b"},
            ],
        },
        "xpu": {
            "value_source": "estimated",
            "devices": [
                {"id": "gpu-b", "physical_node_id": "machine-b", "kind": "gpu"}
            ],
        },
        "communication": {
            "physical_nodes": [{"id": "machine-a"}, {"id": "machine-b"}],
            "links": [
                {"id": "ab", "endpoint_device_ids": ["cpu-a", "cpu-b"], "directed": True},
                {"id": "local", "endpoint_device_ids": ["cpu-b", "gpu-b"], "directed": False},
            ],
        },
    }
