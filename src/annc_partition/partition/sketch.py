"""Adapter for the optional compiled partition_sketch algorithm."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from annc_partition.common.errors import PartitionSpecError
from annc_partition.partition.spec import ExplicitInterfaceSpec, PartitionSpec, load_partition_spec
from annc_partition.reader.reader import SavedModelFile


_POSITIVE_COST_OPTIONS = {
    "cpu_cores", "cpu_freq_mhz", "cpu_bandwidth_gbps",
    "gpu_cores", "gpu_freq_mhz", "gpu_bandwidth_gbps",
}


class SketchHeuristic:
    def __init__(self, variant: str = "v1", *, options: Mapping[str, int | float | str] | None = None):
        if variant not in {"v1", "v2"}:
            raise PartitionSpecError(f"unknown Sketch variant: {variant}")
        self._options = dict(options or {})
        unsupported = self._options.keys() - _POSITIVE_COST_OPTIONS - {"gpu_preset", "gpu_arch", "unknown_dim"}
        if unsupported:
            raise PartitionSpecError(f"unsupported Sketch options: {', '.join(sorted(unsupported))}")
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
        self, model: SavedModelFile, *, interface: ExplicitInterfaceSpec | None = None
    ) -> PartitionSpec:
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
                argv.extend(["--" + name.replace("_", "-"), str(value)])
            if interface is not None:
                interface_path = Path(tmp) / "interface.json"
                interface_path.write_text(json.dumps(interface.to_json_dict()), encoding="utf-8")
                argv.extend(["--interface", str(interface_path)])
            try:
                partition.main(argv)
            except (SystemExit, OSError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
                raise PartitionSpecError(f"{self.id}: {exc}") from exc
            spec = load_partition_spec(spec_path)
        if spec.graph_sha256 != hashlib.sha256(snapshot).hexdigest():
            raise PartitionSpecError("Sketch candidate does not match the model snapshot supplied to Sketch")

        # Preserve the public ANNC audit fields. The original CLI also emits
        # internal thresholds and diagnostics in its temporary candidate.
        origin = dict(spec.origin or ())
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
        if "unknown_dim" in self._options:
            public_origin["unknown_dim"] = self._options["unknown_dim"]
        # ANNC replays the spec by pruning the original input again.
        return replace(spec, graph_sha256=model.sha256, origin=tuple(sorted(public_origin.items())))
