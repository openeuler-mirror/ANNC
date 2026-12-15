"""Scope CLI support boundary and an opt-in real-model planning regression."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

try:
    from tests.helpers import write_inference_model, write_model
except ImportError:  # unittest discovery
    from helpers import write_inference_model, write_model

DLRM_REFERENCE_SHA256 = "b1169e99a834b937feb91e438212acee88305da187224168558c36fa058c43b6"


class ScopeCliTests(unittest.TestCase):
    def test_sketch_reports_missing_wheel(self):
        from annc_partition.common.errors import PartitionSpecError
        from annc_partition.hardware import Hardware
        from annc_partition.partition import GraphPartitioner
        from annc_partition.reader import SavedModelReader

        model = SavedModelReader().read(self.model)
        with patch.dict(sys.modules, {"annc_sketch": None}):
            with self.assertRaisesRegex(PartitionSpecError, "compatible annc-sketch wheel"):
                GraphPartitioner(hardware=Hardware.load(self.hw)).plan(model, heuristic="sketch")

    def test_sketch_cli_forwards_only_explicit_options(self):
        from annc_partition.main import main

        package = Mock()
        package.partition.main.side_effect = ValueError("reached native planner")
        for strategy, variant, options in (
            ("sketch", "--v1", []),
            ("sketch-v2", "--v2", ["--unknown-dim", "1", "--gpu-preset", "a100"]),
            ("sketch", "--v1", ["--ops", "MatMul,BatchMatMulV2,Softmax", "--ignore-device",
                                "--threshold", "0", "--cpu-cores", "16"]),
            ("sketch-v2", "--v2", ["--ops", "MatMul", "--ignore-device", "--threshold", "20000"]),
            ("sketch", "--v1", ["--threshold", "-1"]),
            ("sketch-v2", "--v2", ["--ops", "Softmax"]),
        ):
            with self.subTest(strategy=strategy, options=options):
                package.partition.main.reset_mock()
                with patch.dict(sys.modules, {"annc_sketch": package}):
                    self.assertEqual(main([str(self.model), "--hardware", str(self.hw), "-g", strategy,
                                           *options, "-o", str(self.path / "out")]), 2)
                package.partition.main.assert_called_once()
                argv, = package.partition.main.call_args.args
                spec_path = argv[argv.index("--emit-json") + 1]
                self.assertEqual(argv[1:], [variant, "--emit-json", spec_path, *options])
                self.assertFalse(Path(argv[0]).exists())

    def test_sketch_requires_signature_or_fetch_before_native_call(self):
        from annc_partition.common.errors import PartitionSpecError
        from annc_partition.hardware import Hardware
        from annc_partition.partition import GraphPartitioner
        from annc_partition.reader import SavedModelReader

        model_path = write_model(self.path, [{"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}}])
        model = SavedModelReader().read(model_path)
        package = Mock()
        with patch.dict(sys.modules, {"annc_sketch": package}):
            with self.assertRaisesRegex(PartitionSpecError, "Sketch requires a signature or --fetch"):
                GraphPartitioner(hardware=Hardware.load(self.hw)).plan(model, heuristic="sketch", prune_dead=True)
        package.partition.main.assert_not_called()

    def test_sketch_receives_pruned_snapshot_and_rejects_original_fingerprint(self):
        from annc_partition.common.errors import PartitionSpecError
        from annc_partition.hardware import Hardware
        from annc_partition.partition import GraphPartitioner
        from annc_partition.reader import SavedModelReader

        self.model = write_model(self.path, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "unused", "op": "Identity", "inputs": ["x"], "attrs": {"T": 1}},
            {"name": "y", "op": "Identity", "inputs": ["x"], "attrs": {"T": 1}},
        ])
        model = SavedModelReader().read(self.model)
        package = Mock()

        def propose_for_original_model(argv):
            snapshot = SavedModelReader().read(argv[0])
            self.assertEqual({node.name for node in snapshot.graph_def.node}, {"x", "y"})
            self.assertNotEqual(snapshot.sha256, model.sha256)
            interface_path = Path(argv[argv.index("--interface") + 1])
            interface = json.loads(interface_path.read_text())
            self.assertEqual([item["tensor"] for item in interface["inputs"]], ["x:0"])
            self.assertEqual([(item["name"], item["tensor"]) for item in interface["outputs"]],
                             [("score", "y:0")])
            candidate = {
                "model": {"graph_sha256": model.sha256},
                # This is the optional native wheel's private candidate
                # protocol; SketchHeuristic projects it into public v6.
                "partition": {"targets": [{"id": "gpu", "units": [
                    {"kind": "scope", "id": "features"},
                ]}]},
                "origin": {"kind": "partition-sketch", "variant": "v1", "device": {}},
            }
            Path(argv[argv.index("--emit-json") + 1]).write_text(json.dumps(candidate))

        package.partition.main.side_effect = propose_for_original_model
        with patch.dict(sys.modules, {"annc_sketch": package}):
            with self.assertRaisesRegex(PartitionSpecError, "model snapshot"):
                GraphPartitioner(hardware=Hardware.load(self.hw)).plan(
                    model, heuristic="sketch", fetches=("score=y:0",), prune_dead=True)

    def test_sketch_reports_missing_candidate_origin_fields(self):
        from annc_partition.main import main

        origin = {"kind": "partition-sketch", "variant": "v1", "device": {}}
        for missing in (tuple(origin), ("kind",), ("variant",), ("device",)):
            with self.subTest(missing=missing):
                package = Mock()

                def write_candidate(argv):
                    snapshot = Path(argv[0]).read_bytes()
                    candidate = {
                        "model": {"graph_sha256": hashlib.sha256(snapshot).hexdigest()},
                        # Exercise origin validation after the native wheel
                        # candidate has passed its private-protocol checks.
                        "partition": {"targets": [{"id": "gpu", "units": [
                            {"kind": "scope", "id": "features"},
                        ]}]},
                    }
                    if len(missing) < len(origin):
                        candidate["origin"] = {key: value for key, value in origin.items()
                                               if key not in missing}
                    Path(argv[argv.index("--emit-json") + 1]).write_text(json.dumps(candidate))

                package.partition.main.side_effect = write_candidate
                out = self.path / "out"
                with patch.dict(sys.modules, {"annc_sketch": package}), self.assertLogs("annc_partition.main", "ERROR") as logs:
                    self.assertEqual(main([str(self.model), "--hardware", str(self.hw), "-g", "sketch",
                                           "-o", str(out)]), 2)
                self.assertIn(f"missing origin fields: {', '.join(missing)}", logs.output[0])
                self.assertFalse(out.exists())

    def test_sketch_option_validation(self):
        from annc_partition.common.errors import PartitionSpecError
        from annc_partition.partition import SketchHeuristic

        for options, message in (
            ({"unknown_dim": 0}, "positive integer"),
            ({"gpu_freq_mhz": float("nan")}, "positive and finite"),
            ({"gpu_arch": "invalid"}, "requires a compute capability"),
            ({"emit_json": "other.json"}, "unsupported Sketch options: emit_json"),
            ({"ops": " , "}, "--ops"),
            ({"ops": ["MatMul"]}, "--ops"),
            ({"ignore_device": 1}, "--ignore-device"),
            ({"threshold": True}, "--threshold"),
            ({"threshold": 10.5}, "--threshold"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(PartitionSpecError, message):
                SketchHeuristic(options=options)
        for option, value in (("--unknown-dim", "1"), ("--gpu-cores", "80")):
            with self.subTest(option=option):
                result = self.cli("-g", "scope", option, value, "-o", self.path / "out")
                self.assertEqual(result.returncode, 2)
                self.assertIn("--heuristic sketch or sketch-v2", result.stderr)

    def test_seed_options_are_only_for_sketch(self):
        for source in (("-g", "scope"), ("-c", "plan.json")):
            for option in (("--ops", "MatMul"), ("--ignore-device",), ("--threshold", "0")):
                with self.subTest(source=source, option=option):
                    result = self.cli(*source, *option, "-o", self.path / "out")
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("--heuristic sketch or sketch-v2", result.stderr)
        bad = self.cli("-g", "sketch", "--threshold", "0.5", "-o", self.path / "out")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--threshold: invalid int", bad.stderr)
        self.assertFalse((self.path / "out").exists())

    @unittest.skipUnless(importlib.util.find_spec("annc_sketch"), "optional Sketch wheel")
    def test_sketch_native_export_and_replay(self):
        # The optional compiled wheel test runs with an explicit rich hardware fixture.
        shape = [[1024, 1024]]
        self.model = write_model(self.path, [
            {"name": "x", "op": "Placeholder", "attrs": {"dtype": 1, "_output_shapes": shape}},
            {"name": "bias", "op": "Placeholder", "attrs": {"dtype": 1, "_output_shapes": [[-1, 1024]]}},
            {"name": "mm", "op": "MatMul", "inputs": ["x", "x"], "device": "/device:GPU:0",
             "attrs": {"T": 1, "_output_shapes": shape}},
            {"name": "discarded_mm", "op": "MatMul", "inputs": ["x", "x"], "attrs": {"T": 1, "_output_shapes": shape}},
            {"name": "sum", "op": "AddV2", "inputs": ["mm", "bias"], "attrs": {"T": 1, "_output_shapes": shape}},
        ])
        original_hash = hashlib.sha256(Path(self.model).read_bytes()).hexdigest()
        for strategy, variant in (("sketch", "v1"), ("sketch-v2", "v2")):
            out = self.path / strategy
            threshold = ["--threshold", "0"] if variant == "v2" else []
            result = self.cli("-g", strategy, "--hardware", self.two_machine_hw, "--fetch", "scores=sum",
                              "--ops", "MatMul", *threshold,
                              "--fetch", "projected=mm:0", "--unknown-dim", "128", "--cpu-cores", "16",
                              "--cpu-freq-mhz", "2300", "--gpu-preset", "a100", "-o", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            origin = json.loads((out / "partition-spec.json").read_text())["origin"]
            self.assertEqual(origin["variant"], variant)
            self.assertEqual(origin["ops"], "MatMul")
            self.assertNotIn("ignore_device", origin)
            if threshold:
                self.assertEqual(origin["threshold_ns"], 0)
            manifest = json.loads((out / "output-manifest.json").read_bytes())
            self.assertEqual(manifest["pruning"]["dead_node_count"], 1)
            self.assertFalse(manifest["deployable"])
            self.assertTrue(json.loads((out / "communication-plan.json").read_bytes())["calls"])
            for side in ("cpu", "gpu"):
                self.assertTrue((out / side / "saved_model.pb").is_file())

        out = self.path / "sketch"
        spec = out / "partition-spec.json"
        payload = json.loads(spec.read_text())
        self.assertEqual(payload["model"]["graph_sha256"], original_hash)
        self.assertEqual(hashlib.sha256(Path(self.model).read_bytes()).hexdigest(), original_hash)
        origin = payload["origin"]
        self.assertEqual(origin["version"], importlib.metadata.version("annc-sketch"))
        self.assertEqual(origin["unknown_dim"], 128)
        self.assertEqual(origin["device"]["cpu"]["cores"], 16)
        self.assertEqual(origin["device"]["gpu"]["architecture"], "8.0")
        self.assertNotIn("metrics", origin)
        self.assertNotIn("threshold_ns", origin)
        replay = self.path / "sketch-replay"
        result = self.cli("-c", spec, "--hardware", self.two_machine_hw, "-o", replay)
        self.assertEqual(result.returncode, 0, result.stderr)
        for path in out.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (replay / path.relative_to(out)).read_bytes())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.model = write_inference_model(self.path, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'features/lookup', 'op': 'GatherV2', 'inputs': ['input'],
             'attrs': {'Tparams': 1, 'Tindices': 3}},
            {'name': 'layers/project', 'op': 'MatMul', 'inputs': ['features/lookup'], 'attrs': {'T': 1}}])
        self.hw = self.path / 'hardware.json'
        self.hw.write_text(json.dumps({
            'schema_version': 1, 'host_device_id': 'cpu0',
            'cpu': {'devices': [{'id': 'cpu0', 'physical_node_id': 'local'}]},
            'xpu': {'devices': [{'id': 'gpu0', 'physical_node_id': 'local', 'kind': 'gpu'}]},
            'communication': {
                'physical_nodes': [{'id': 'local'}],
                'links': [
                    {'id': 'cg', 'endpoint_device_ids': ['cpu0', 'gpu0'], 'directed': True},
                    {'id': 'gc', 'endpoint_device_ids': ['gpu0', 'cpu0'], 'directed': True}]},
        }))
        self.public_two_machine_hw = Path(__file__).resolve().parents[1] / "config/hardware/cpu-entry-two-machine.json"
        # Keep the public fixture intact.  Successful Scope CLI cases use an
        # explicitly supported CPU-A <-> CPU-B <-> GPU-B tree instead of
        # mutating the published configuration in place.
        payload = {
            'schema_version': 1,
            'host_device_id': 'cpu-a',
            'cpu': {'devices': [
                {'id': 'cpu-a', 'physical_node_id': 'machine-a'},
                {'id': 'cpu-b', 'physical_node_id': 'machine-b'},
            ]},
            'xpu': {'devices': [
                {'id': 'gpu-b', 'physical_node_id': 'machine-b', 'kind': 'gpu'},
            ]},
            'communication': {
                'physical_nodes': [{'id': 'machine-a'}, {'id': 'machine-b'}],
                'links': [
                    {'id': 'a-to-b', 'endpoint_device_ids': ['cpu-a', 'cpu-b'], 'directed': True},
                    {'id': 'b-to-a', 'endpoint_device_ids': ['cpu-b', 'cpu-a'], 'directed': True},
                    {'id': 'cpu-to-gpu', 'endpoint_device_ids': ['cpu-b', 'gpu-b'], 'directed': True},
                    {'id': 'gpu-to-cpu', 'endpoint_device_ids': ['gpu-b', 'cpu-b'], 'directed': True},
                ],
            },
        }
        self.two_machine_hw = self.path / 'tree-hardware.json'
        self.two_machine_hw.write_text(json.dumps(payload))

    def cli(self, *args, seed='1'):
        return subprocess.run([sys.executable, '-m', 'annc_partition', self.model, *map(str, args)],
                              capture_output=True, text=True, check=False, timeout=120,
                              env={**os.environ, 'PYTHONHASHSEED': seed,
                                   'TF_CPP_MIN_LOG_LEVEL': '2', 'CUDA_VISIBLE_DEVICES': ''})

    def test_export_repeat_and_config_replay(self):
        snapshots = []
        # LookupTableFindV2 makes a nontrivial atomic group; hash seeds must not affect the spec.
        self.model = write_inference_model(self.path, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'entry/x', 'op': 'GatherV2', 'inputs': ['input'], 'attrs': {'Tparams': 1, 'Tindices': 3}},
            {'name': 'a/x', 'op': 'MatMul', 'inputs': ['entry/x'], 'attrs': {'T': 1}},
            {'name': 'b/table', 'op': 'HashTableV2', 'attrs': {'key_dtype': 1, 'value_dtype': 1}},
            {'name': 'b/x', 'op': 'LookupTableFindV2', 'inputs': ['b/table', 'a/x', 'a/x'],
             'attrs': {'Tin': 1, 'Tout': 1}},
            {'name': 'c/x', 'op': 'MatMul', 'inputs': ['b/x'], 'attrs': {'T': 1}},
            {'name': 'd/x', 'op': 'GatherV2', 'inputs': ['c/x'], 'attrs': {'Tparams': 1, 'Tindices': 3}}],
            name='atomic.pb')
        raw = Path(self.model).read_bytes()
        hardware_path = self.two_machine_hw
        first = self.path / 'first'
        policy = self.path / 'ops.json'
        policy.write_text('{"cpu": ["GatherV2"], "gpu": ["MatMul"]}')
        for name, args, seed in (
            ('first', ('-g', 'scope', '--hardware', hardware_path, '--op-affinity', policy), '1'),
            ('repeat', ('-g', 'scope', '--hardware', hardware_path, '--op-affinity', policy), '2'),
            ('replay', ('-c', first / 'partition-spec.json', '--hardware', hardware_path), '3'),
        ):
            out = self.path / name
            result = self.cli(*args, '-o', out, seed=seed)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('deployable=false', result.stdout)
            snapshots.append({p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()})
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertEqual(snapshots[0], snapshots[2])
        self.assertEqual(Path(self.model).read_bytes(), raw)

    def test_fetches_build_and_replay_signature_without_model_spec(self):
        nodes = [
            {'name': 'x', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'unused', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'front/x', 'op': 'GatherV2', 'inputs': ['x'], 'attrs': {'Tparams': 1, 'Tindices': 3}},
            {'name': 'dense/mm', 'op': 'MatMul', 'inputs': ['front/x', 'front/x'], 'attrs': {'T': 1}},
            {'name': 'dense/copy', 'op': 'Identity', 'inputs': ['dense/mm'], 'attrs': {'T': 1}},
        ]
        self.model = write_model(self.path, nodes)
        out = self.path / 'auto'
        policy = self.path / 'ops.json'
        policy.write_text('{"cpu": [], "gpu": ["MatMul"]}')
        hardware_path = self.two_machine_hw
        args = ('-g', 'scope', '--hardware', hardware_path, '--op-affinity', policy)
        run = self.cli(*args, '--fetch', 'copied=dense/copy:0', '--fetch', 'dense/mm', '-o', out)
        self.assertEqual(run.returncode, 0, run.stderr)
        spec = json.loads((out / 'partition-spec.json').read_bytes())
        interface = spec['model']['interface']
        self.assertEqual([i['name'] for i in interface['inputs']], ['x'])
        self.assertEqual({i['name']: (i['tensor'], i['dtype']) for i in interface['outputs']},
                         {'copied': ('dense/copy:0', 'float32'), 'dense/mm': ('dense/mm:0', 'float32')})
        replay = self.path / 'replay'
        result = self.cli('-c', out / 'partition-spec.json', '--hardware', hardware_path, '-o', replay)
        self.assertEqual(result.returncode, 0, result.stderr)
        for file in out.rglob('*'):
            if file.is_file():
                self.assertEqual(file.read_bytes(), (replay / file.relative_to(out)).read_bytes())
        self.model = write_inference_model(self.path, nodes)
        signed = self.cli(*args, '--fetch', 'dense/mm', '-o', self.path / 'signed')
        self.assertEqual(signed.returncode, 2)
        self.assertIn('SignatureDef', signed.stderr)

    def test_single_machine_requires_explicit_downstream_support(self):
        before = Path(self.model).read_bytes()
        out = self.path / 'out'
        result = self.cli('-g', 'scope', '--hardware', self.hw, '-o', out)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('exactly two targets', result.stderr)
        self.assertFalse(out.exists())
        self.assertEqual(Path(self.model).read_bytes(), before)

    def test_public_two_machine_config_reports_unsupported_scope_topology(self):
        out = self.path / 'public-config'
        result = self.cli('-g', 'scope', '--hardware', self.public_two_machine_hw, '-o', out)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('unsupported_route_topology', result.stderr)
        self.assertFalse(out.exists())

    def test_affinity_option_requires_scope_source(self):
        policy = self.path / 'ops.json'
        policy.write_text('{"cpu": ["MatMul"], "gpu": []}')
        out = self.path / 'out'
        result = self.cli('-c', 'unused.json', '--op-affinity', policy, '-o', out)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('requires --heuristic scope', result.stderr)
        self.assertFalse(out.exists())

    def test_invalid_scope_options_leave_no_output(self):
        policy = self.path / 'bad.json'
        policy.write_text('{"cpu": ["MatMul"], "gpu": ["MatMul"]}')
        for args, message in (
            (('-g', 'scope'), 'explicit rich Hardware v1'),
            (('-g', 'scope', '--hardware', self.two_machine_hw, '--op-affinity', policy), 'both groups'),
            (('-c', 'unused.json', '--op-affinity', policy), 'requires --heuristic scope'),
        ):
            with self.subTest(args=args):
                out = self.path / 'out'
                result = self.cli(*args, '-o', out)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertFalse(out.exists())

    def test_affinity_override_assigns_whole_scopes_to_hardware_devices(self):
        self.model = write_inference_model(self.path, [
            {'name': 'input', 'op': 'Placeholder', 'attrs': {'dtype': 1}},
            {'name': 'features/x', 'op': 'GatherV2', 'inputs': ['input'],
             'attrs': {'Tparams': 1, 'Tindices': 3}},
            {'name': 'accelerator/x', 'op': 'GatherV2', 'inputs': ['features/x'],
             'attrs': {'Tparams': 1, 'Tindices': 3}},
            {'name': 'layers/x', 'op': 'MatMul', 'inputs': ['accelerator/x'], 'attrs': {'T': 1}}])
        policy = self.path / 'ops.json'
        policy.write_text('{"cpu": ["MatMul"], "gpu": ["GatherV2"]}')
        hardware_path = self.two_machine_hw
        out = self.path / 'affinity'
        result = self.cli('-g', 'scope', '--hardware', hardware_path,
                          '--op-affinity', policy, '-o', out)
        self.assertEqual(result.returncode, 0, result.stderr)
        spec = json.loads((out / 'partition-spec.json').read_bytes())
        self.assertEqual(spec['schema_version'], 6)
        self.assertEqual(spec['origin']['id'], 'scope-four-stage')
        target_machines = {target['id']: target['machine_id'] for target in spec['partition']['targets']}
        expected_machine = {'cpu-a': 'machine-a', 'cpu-b': 'machine-b', 'gpu-b': 'machine-b'}
        owners = {
            unit['id']: group['device_id']
            for target in spec['partition']['targets']
            for group in target['devices']
            for unit in group['units']
        }
        self.assertEqual(set(target_machines.values()), {'machine-a', 'machine-b'})
        self.assertEqual(owners, {'input': 'cpu-a', 'features': 'cpu-a', 'accelerator': 'gpu-b', 'layers': 'cpu-b'})
        self.assertEqual(
            {group['device_id']: target['machine_id']
             for target in spec['partition']['targets'] for group in target['devices']},
            expected_machine,
        )

    @unittest.skipUnless(os.environ.get('ANNC_PARTITION_TEST_DLRM'), 'set ANNC_PARTITION_TEST_DLRM to saved_model.pb')
    def test_dlrm_planning_targets_two_physical_machines(self):
        from annc_partition.hardware import Hardware
        from annc_partition.partition import GraphPartitioner
        from annc_partition.reader import SavedModelReader
        self.model = os.environ['ANNC_PARTITION_TEST_DLRM']
        model = Path(self.model)
        if hashlib.sha256(model.read_bytes()).hexdigest() != DLRM_REFERENCE_SHA256:
            self.skipTest('DLRM fingerprint differs from the reference graph')
        before = {p.relative_to(model.parent): hashlib.sha256(p.read_bytes()).digest()
                  for p in model.parent.rglob('*') if p.is_file()}
        hardware = Hardware.load(self.two_machine_hw)
        source = SavedModelReader().read(model)
        candidate = GraphPartitioner(hardware=hardware).design(
            source, heuristic='scope', prune_dead=True
        ).candidate
        target_machines = {target.id: target.machine_id for target in candidate.spec.targets}
        device_ids = {device_id for _, device_id in candidate.node_devices}
        self.assertEqual(set(target_machines.values()), {'machine-a', 'machine-b'})
        self.assertEqual(target_machines[candidate.spec.host], hardware.host_machine_id)
        self.assertTrue({'cpu-a', 'gpu-b'} <= device_ids)
        self.assertEqual(before, {p.relative_to(model.parent): hashlib.sha256(p.read_bytes()).digest()
                                  for p in model.parent.rglob('*') if p.is_file()})
