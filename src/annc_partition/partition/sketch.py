"""Adapter for the optional compiled partition_sketch algorithm."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from annc_partition.common.errors import PartitionSpecError
from annc_partition.common.config import default_init_collections
from annc_partition.hardware import Hardware
from annc_partition.partition.placement import expand_units
from annc_partition.partition.spec import (
    DeviceGroupSpec,
    ExplicitInterfaceSpec,
    PartitionSpec,
    PartitionUnitSpec,
    TargetSpec,
)
from annc_partition.reader.reader import SavedModelFile


_POSITIVE_COST_OPTIONS = {
    "cpu_cores", "cpu_freq_mhz", "cpu_bandwidth_gbps",
    "gpu_cores", "gpu_freq_mhz", "gpu_bandwidth_gbps",
}


def _gpu_target_groups(view, members, gpu_nodes, gpu_device, cpus):
    """Keep the remote cut intact and split only scopes with mixed placement."""
    from tensorflow import DeviceSpec

    cpu = next((d for d in cpus if d.machine_id == gpu_device.machine_id), None)
    if cpu is None:
        return (DeviceGroupSpec(gpu_device.id, tuple(members)),)

    devices = {}
    for name in sorted(gpu_nodes):
        binding = view.nodes[name].device
        try:
            on_cpu = binding and DeviceSpec.from_string(binding).device_type == "CPU"
        except ValueError as exc:
            raise PartitionSpecError(f"Sketch node {name!r} has invalid device {binding!r}") from exc
        devices[name] = cpu.id if on_cpu else gpu_device.id

    groups = {cpu.id: set(), gpu_device.id: set()}
    remaining = gpu_nodes.copy()
    for unit, expanded in members.items():
        names = expanded & gpu_nodes
        owners = {devices[name] for name in names}
        if len(owners) == 1:
            groups[owners.pop()].add(unit)
            remaining.difference_update(names)
    # Mixed scopes and implicit control-flow members need explicit node ownership.
    for name in remaining:
        groups[devices[name]].add(PartitionUnitSpec("node", name))
    return tuple(
        DeviceGroupSpec(device, tuple(sorted(units, key=PartitionUnitSpec.key)))
        for device, units in sorted(groups.items()) if units
    )


class SketchHeuristic:
    OPTION_NAMES = frozenset(_POSITIVE_COST_OPTIONS | {
        "gpu_preset", "gpu_arch", "unknown_dim", "ops", "ignore_device", "threshold",
    })

    def __init__(
        self, variant: str = "v1", *, options: Mapping[str, bool | int | float | str] | None = None,
    ):
        if variant not in {"v1", "v2"}:
            raise PartitionSpecError(f"unknown Sketch variant: {variant}")
        self._options = dict(options or {})
        unsupported = self._options.keys() - self.OPTION_NAMES
        if unsupported:
            raise PartitionSpecError(f"unsupported Sketch options: {', '.join(sorted(unsupported))}")
        if "ops" in self._options:
            raw = self._options["ops"]
            ops = [op.strip() for op in raw.split(",")] if isinstance(raw, str) else []
            if not ops or not all(ops):
                raise PartitionSpecError("--ops requires comma-separated non-empty operator types")
            self._options["ops"] = ",".join(ops)
        if "ignore_device" in self._options:
            if not isinstance(self._options["ignore_device"], bool):
                raise PartitionSpecError("--ignore-device must be a boolean")
            if not self._options["ignore_device"]:
                del self._options["ignore_device"]
        if "threshold" in self._options and type(self._options["threshold"]) is not int:
            raise PartitionSpecError("--threshold must be an integer number of nanoseconds")
        unknown_dim = self._options.get("unknown_dim")
        if "unknown_dim" in self._options and (type(unknown_dim) is not int or unknown_dim < 1):
            raise PartitionSpecError("--unknown-dim must be a positive integer")
        gpu_arch = self._options.get("gpu_arch")
        if "gpu_arch" in self._options and (
            not isinstance(gpu_arch, str) or not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+)?", gpu_arch)
        ):
            raise PartitionSpecError("--gpu-arch requires a compute capability, e.g. 8.0")
        for name in sorted(self._options.keys() & _POSITIVE_COST_OPTIONS):
            value = self._options[name]
            if not isinstance(value, (int, float)) or value <= 0 or not math.isfinite(value):
                raise PartitionSpecError(f"--{name.replace('_', '-')} must be positive and finite")
        self.variant = variant
        self.id = "sketch" if variant == "v1" else "sketch-v2"

    def propose(
        self,
        model: SavedModelFile,
        *,
        interface: ExplicitInterfaceSpec | None = None,
        hardware: Hardware,
        custom_ops=None,
    ) -> PartitionSpec:
        if not isinstance(hardware, Hardware):
            raise PartitionSpecError("Sketch requires rich Hardware v1")
        if not all(device.machine_id for device in hardware.devices):
            raise PartitionSpecError("Sketch requires physical_node_id for every Hardware device")
        cpus = [device for device in hardware.devices if device.type == "cpu"]
        gpus = [device for device in hardware.devices if device.type == "gpu"]
        if len(cpus) < 1 or len(gpus) != 1:
            raise PartitionSpecError("Sketch requires rich Hardware v1 with one GPU and at least one CPU")
        host_device = next(device for device in cpus if device.id == hardware.host)
        gpu_device = gpus[0]
        try:
            from annc_sketch import partition
        except ImportError as exc:
            raise PartitionSpecError(
                f"cannot import annc_sketch ({exc}); install the compatible annc-sketch wheel "
                "in this Python environment"
            ) from exc
        if interface is None and not model.meta_graph.signature_def:
            raise PartitionSpecError("Sketch requires a signature or --fetch")

        if model.meta_graph_index != 0:
            raise PartitionSpecError("Sketch's file entry point reads the first MetaGraph only")

        snapshot = model.serialized_bytes
        with TemporaryDirectory(prefix="annc-sketch-") as tmp:
            model_path = Path(tmp) / "saved_model.pb"
            model_path.write_bytes(snapshot)
            spec_path = Path(tmp) / "spec.json"
            argv = [str(model_path), f"--{self.variant}", "--emit-json", str(spec_path)]
            for name, value in self._options.items():
                argv.append("--" + name.replace("_", "-"))
                if name != "ignore_device":
                    argv.append(str(value))
            if interface is not None:
                interface_path = Path(tmp) / "interface.json"
                interface_path.write_text(json.dumps(interface.to_json_dict()), encoding="utf-8")
                argv.extend(["--interface", str(interface_path)])
            try:
                partition.main(argv)
                candidate = json.loads(spec_path.read_text(encoding="utf-8"))
            except (SystemExit, OSError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
                raise PartitionSpecError(f"{self.id}: {exc}") from exc
        if not isinstance(candidate, dict):
            raise PartitionSpecError(f"{self.id}: Sketch did not emit a candidate object")
        candidate_model = candidate.get("model")
        candidate_partition = candidate.get("partition")
        if not isinstance(candidate_model, dict) or not isinstance(candidate_partition, dict):
            raise PartitionSpecError(f"{self.id}: Sketch candidate is missing model or partition")
        if candidate_model.get("graph_sha256") != hashlib.sha256(snapshot).hexdigest():
            raise PartitionSpecError("Sketch candidate does not match the model snapshot supplied to Sketch")
        candidate_targets = candidate_partition.get("targets")
        if not isinstance(candidate_targets, list):
            raise PartitionSpecError(f"{self.id}: Sketch candidate is missing partition.targets")
        gpu_targets = [item for item in candidate_targets if isinstance(item, dict) and item.get("id") == "gpu"]
        if len(gpu_targets) != 1 or not isinstance(gpu_targets[0].get("units"), list):
            raise PartitionSpecError(f"{self.id}: Sketch candidate must declare one gpu target with units")
        if not gpu_targets[0]["units"]:
            raise PartitionSpecError(f"{self.id}: Sketch gpu units must not be empty")
        selected = []
        for item in gpu_targets[0]["units"]:
            if not isinstance(item, dict) or item.get("kind") not in {"node", "scope"} or not isinstance(item.get("id"), str):
                raise PartitionSpecError(f"{self.id}: Sketch emitted an invalid placement unit")
            selected.append(PartitionUnitSpec(item["kind"], item["id"]))
        selected = tuple(sorted(set(selected), key=lambda unit: unit.key()))
        from annc_partition.reader.graph import (
            GraphView,
            control_flow_regions,
            scope_index,
            shared_infrastructure_nodes,
        )

        view = GraphView.from_graph_def(model.graph_def, label=model.path, custom_ops=custom_ops)
        infrastructure = shared_infrastructure_nodes(
            view, model.meta_graph, default_init_collections()
        )
        nodes = set(view.nodes) - set(infrastructure)
        scopes = scope_index(view) if any(unit.kind == "scope" for unit in selected) else {}
        members = expand_units(view, scopes, selected, "gpu", infrastructure)
        gpu_nodes = set().union(*members.values()) & nodes
        for region in control_flow_regions(view):
            if gpu_nodes.intersection(region):
                gpu_nodes.update(set(region) & nodes)
        cpu_units = tuple(PartitionUnitSpec("node", name) for name in sorted(nodes - gpu_nodes))
        cpu_group = DeviceGroupSpec(host_device.id, cpu_units)
        if host_device.machine_id == gpu_device.machine_id:
            gpu_group = DeviceGroupSpec(gpu_device.id, selected)
            targets = (TargetSpec("cpu", host_device.machine_id, (cpu_group, gpu_group)),)
        else:
            groups = _gpu_target_groups(view, members, gpu_nodes, gpu_device, cpus)
            targets = (
                TargetSpec("cpu", host_device.machine_id, (cpu_group,)),
                TargetSpec("gpu", gpu_device.machine_id, groups),
            )
        # Preserve the public ANNC audit fields. The original CLI also emits
        # internal thresholds and diagnostics in its temporary candidate.
        raw_origin = candidate.get("origin")
        origin = raw_origin if isinstance(raw_origin, dict) else {}
        origin_fields = ("kind", "variant", "device")
        missing = [key for key in origin_fields if key not in origin]
        if missing:
            raise PartitionSpecError(
                f"{self.id}: Sketch candidate is missing origin fields: {', '.join(missing)}"
            )
        public_origin = {key: origin[key] for key in origin_fields}
        try:
            public_origin["version"] = version("annc-sketch")
        except PackageNotFoundError as exc:
            raise PartitionSpecError("install the compatible annc-sketch wheel in this Python environment") from exc
        for key in ("unknown_dim", "ops", "ignore_device", "threshold"):
            if key in self._options:
                public_origin["threshold_ns" if key == "threshold" else key] = self._options[key]
        # ANNC replays the spec by pruning the original input again.
        return PartitionSpec(
            graph_sha256=model.sha256,
            targets=targets,
            host="cpu",
            tags=tuple(sorted(model.tags)) if model.tags else None,
            origin=tuple(sorted(public_origin.items())),
            infrastructure_init_collections=default_init_collections(),
            interface=interface,
        )
