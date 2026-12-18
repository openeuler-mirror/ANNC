"""CLI behavior checks for the minimal split-design spike."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from tests.partition_fixtures import hardware_payload
except ImportError:  # discovered as top-level modules
    from partition_fixtures import hardware_payload
import annc_partition
from annc_partition.cli import Cli
from annc_partition.main import main

try:
    import tensorflow  # noqa: F401

    HAS_TF = True
except ImportError:
    HAS_TF = False

if HAS_TF:
    from tensorflow.core.protobuf import saved_model_pb2

    try:
        from tests.helpers import ACYCLIC_PIPELINE, write_inference_model, write_model
        from tests.op_spec_fixture import write_call_op_spec
        from tests.target_fixtures import SPEC
    except ImportError:  # discovered as top-level modules
        from helpers import ACYCLIC_PIPELINE, write_inference_model, write_model
        from op_spec_fixture import write_call_op_spec
        from target_fixtures import SPEC


def _nodes(path: Path) -> dict:
    saved_model = saved_model_pb2.SavedModel()
    saved_model.ParseFromString(path.read_bytes())
    return {node.name: node for node in saved_model.meta_graphs[0].graph_def.node}


class CliRunnerMixin:

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        args = list(args)
        flag = "-c" if "-c" in args else "--config" if "--config" in args else None
        if flag and hasattr(self, "directory"):
            config = Path(args[args.index(flag)+1])
            if config.is_file():
                partition = json.loads(config.read_text())["partition"]
                machines = tuple(target["machine_id"] for target in partition["targets"])
                host_id = partition.get("host", "cpu")
                host = next(target["machine_id"] for target in partition["targets"] if target["id"] == host_id)
                hardware = self.directory / "hardware.json"
                hardware.write_text(json.dumps(hardware_payload(machines, host)))
                args.extend(("--hardware", str(hardware)))
        return subprocess.run(
            [sys.executable, "-m", "annc_partition", *args],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env={
                **os.environ,
                "TF_CPP_MIN_LOG_LEVEL": "2",
                "CUDA_VISIBLE_DEVICES": "",
            },
        )


class CliTests(CliRunnerMixin, unittest.TestCase):
    def test_help_and_version(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SAVED_MODEL", result.stdout)
        self.assertIn("--config", result.stdout)
        self.assertIn("--heuristic", result.stdout)
        self.assertIn("partition-graph.json", result.stdout)
        self.assertNotIn("--communication", result.stdout)
        self.assertNotIn("--interface", result.stdout)

        result = self.run_cli("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), annc_partition.__version__)

    def test_model_and_source_are_required(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertIn("[annc] error:", result.stderr)

        with tempfile.TemporaryDirectory() as directory:
            result = self.run_cli(
                "/definitely/missing/model.pb", "-o", directory
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("one of the arguments", result.stderr)

        result = self.run_cli(
            "/definitely/missing/model.pb", "--heuristic", "scope"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("-o/--output", result.stderr)

    def test_unknown_option_fails_with_help(self):
        result = self.run_cli(
            "/definitely/missing/model.pb", "--config", "x", "-o", "out",
            "--compare",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments", result.stderr)

    def test_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_cli(
                "/definitely/missing/model.pb", "--heuristic", "scope",
                "-o", directory,
            )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("[annc] error: main:", result.stderr)
        self.assertIn("file not found", result.stderr)

    def test_unknown_heuristic_id_fails_at_parse(self):
        result = self.run_cli(
            "/definitely/missing/model.pb", "--heuristic", "magic", "-o", "out"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

    def test_granularity_defaults_to_region(self):
        cli = Cli().parse(["model.pb", "-g", "scope", "-o", "out"])
        self.assertEqual(cli.get_granularity(), "region")

        cli = Cli().parse(
            ["model.pb", "-g", "scope", "-o", "out", "--granularity", "target"]
        )
        self.assertEqual(cli.get_granularity(), "target")

    def test_unknown_granularity_fails_at_parse(self):
        result = self.run_cli(
            "/definitely/missing/model.pb",
            "--heuristic",
            "scope",
            "-o",
            "out",
            "--granularity",
            "device",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

    def test_call_options_and_plan_only_are_parsed(self):
        cli = Cli().parse(
            ["model.pb", "-g", "scope", "-o", "out", "--granularity", "target",
             "--call-option", "gpu=8", "--call-option", "npu=-3"]
        )
        self.assertEqual(cli.get_call_options(), {"gpu": 8, "npu": -3})
        self.assertFalse(cli.get_plan_only())
        cli = Cli().parse(
            ["model.pb", "-g", "scope", "-o", "out", "--granularity", "target", "--plan-only"]
        )
        self.assertTrue(cli.get_plan_only())
        self.assertEqual(cli.get_call_options(), {})
        cli = Cli().parse(["model.pb", "-g", "scope", "-o", "out"])
        self.assertEqual((cli.get_plan_only(), cli.get_call_options()), (False, {}))

    def test_call_option_and_plan_only_misuse_fails_at_parse(self):
        for options, message in (
            (["--granularity", "target", "--call-option", "gpu"], "TARGET=INT"),
            (["--granularity", "target", "--call-option", "gpu=8.0"], "TARGET=INT"),
            (["--granularity", "target", "--call-option", "=8"], "TARGET=INT"),
            (["--granularity", "target", "--call-option", "gpu=8", "--call-option", "gpu=9"],
             "repeats target 'gpu'"),
            (["--call-option", "gpu=8"], "requires --granularity target"),
            (["--plan-only"], "requires --granularity target"),
            (["--granularity", "target", "--plan-only", "--call-option", "gpu=8"],
             "without --plan-only"),
        ):
            with self.subTest(options=options):
                result = self.run_cli(
                    "/definitely/missing/model.pb", "--heuristic", "scope", "-o", "out",
                    *options,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)

    def test_option_accessors(self):
        cli = Cli().parse(["model.pb", "-g", "scope", "-o", "out-g"])
        self.assertFalse(cli.verbose)
        self.assertEqual(cli.get_model_path(), "model.pb")
        self.assertEqual(cli._options["output"], "out-g")

        cli = Cli().parse(
            ["model.pb", "-c", "spec.json", "-o", "out", "-v"]
        )
        self.assertTrue(cli.verbose)
        self.assertEqual(cli.verbosity, 1)
        self.assertEqual(cli._options["config"], "spec.json")
        self.assertEqual(cli._options["output"], "out")

        cli = Cli().parse(["model.pb", "-g", "scope", "-o", "out-vv", "-vv"])
        self.assertTrue(cli.verbose)
        self.assertEqual(cli.verbosity, 2)

    def test_in_process_main_maps_domain_errors(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(
                [
                    "/definitely/missing/model.pb",
                    "--heuristic",
                    "scope",
                    "-o",
                    "unused",
                ]
            )
        self.assertEqual(code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("[annc] error: main:", stderr.getvalue())


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CliPipelineTests(CliRunnerMixin, unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.model_path = write_inference_model(self.directory, ACYCLIC_PIPELINE)

    def _write_default_spec(self, model_path=None) -> Path:
        from annc_partition.reader import SavedModelReader

        model = SavedModelReader().read(model_path or self.model_path)
        spec_path = self.directory / "default-spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [
                                {"kind": "scope", "id": "gpu"}
                            ]}]},
                        ],
                        "host": "cpu",

                    },
                }
            )
        )
        return spec_path

    def test_scope_defaults_to_cpu_only_diagnostic(self):
        output = self.directory / "out-scope"
        result = self.run_cli(
            self.model_path, "--heuristic", "scope", "--output", str(output)
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("explicit rich Hardware v1", result.stderr)
        self.assertFalse(output.exists())

    def test_unresolvable_assignment_exits_with_domain_error(self):
        from annc_partition.reader import SavedModelReader

        model = SavedModelReader().read(self.model_path)
        spec_path = self.directory / "empty-host.json"
        spec_path.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "scope", "id": "cpu"}]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [
                                {"kind": "scope", "id": "gpu"}
                            ]}]},
                        ],
                        "host": "cpu",

                    },
                }
            )
        )
        output = self.directory / "out-empty-host"
        result = self.run_cli(
            self.model_path, "--config", str(spec_path), "--output", str(output)
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not covered by any target", result.stderr)
        self.assertFalse(output.exists())

    def test_config_design_roundtrip(self):
        spec_path = self._write_default_spec()
        output = self.directory / "out-config-roundtrip"
        result = self.run_cli(
            self.model_path, "--config", str(spec_path), "--output", str(output)
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("deployable=false", result.stdout)
        self.assertTrue((output / "communication-plan.json").is_file())
        self.assertTrue((output / "cpu" / "saved_model.pb").is_file())
        self.assertTrue((output / "gpu" / "saved_model.pb").is_file())
        self.assertTrue((output / "partition-spec.json").is_file())
        self.assertTrue((output / "partition-graph.json").is_file())
        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertFalse(manifest["deployable"])
        report = json.loads((output / "validation-report.json").read_text())
        sides = {side["id"]: side["nodes"] for side in report["sides"]}
        self.assertEqual(sides["gpu"], ["gpu/gemm", "gpu/out"])


    def test_default_pipeline_writes_connected_plan_and_manifest(self):
        spec_path = self._write_default_spec()
        output = self.directory / "out-communication"
        result = self.run_cli(
            self.model_path,
            "--config",
            str(spec_path),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("deployable=false", result.stdout)
        self.assertIn(
            "[annc] warning: communication: communication plan validated "
            "(deployable=false); runtime execution and numeric comparison are "
            "not verified",
            result.stderr,
        )
        self.assertTrue((output / "communication-plan.json").is_file())
        plan = json.loads((output / "communication-plan.json").read_text())
        self.assertEqual(plan["schema_version"], 2)
        self.assertEqual(plan["interface"]["signature_name"], "serving_default")
        self.assertNotIn("kind", plan["calls"][0]["origin"])
        self.assertNotIn("external", plan["callees"][0])
        manifest = json.loads((output / "output-manifest.json").read_text())
        self.assertTrue(manifest["communication"]["validated"])
        self.assertFalse(manifest["deployable"])

    def test_config_success_verbose_logs(self):
        spec_path = self._write_default_spec()
        output = self.directory / "out-config-verbose"
        result = self.run_cli(
            self.model_path, "--config", str(spec_path), "--output", str(output), "-v"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[annc] info: reader.reader: read ", result.stderr)
        self.assertIn("[annc] info: partition.partition: plan:", result.stderr)
        self.assertIn(
            "[annc] info: output.output: wrote connected SavedModels to ",
            result.stderr,
        )

    def test_debug_level_adds_module_details(self):
        output = self.directory / "out-debug"
        spec_path = self._write_default_spec()
        result = self.run_cli(
            self.model_path, "--config", str(spec_path), "--output", str(output), "-vv"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for module in ("reader.reader", "partition.partition", "validate.validator", "output.output"):
            self.assertIn(f"[annc] debug: {module}:", result.stderr)
        self.assertTrue(
            all(line.startswith("[annc] ") for line in result.stderr.splitlines() if line)
        )

    def test_existing_non_empty_output_refuses(self):
        output = self.directory / "out-full"
        output.mkdir()
        (output / "keep.txt").write_text("keep")
        spec_path = self._write_default_spec()
        result = self.run_cli(
            self.model_path, "--config", str(spec_path), "--output", str(output)
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-empty", result.stderr)

    def test_target_granularity_writes_only_the_plan_and_audit_files(self):
        spec = self._write_default_spec()
        first = self.directory / "out-target"
        second = self.directory / "out-target-repeat"
        for output in (first, second):
            result = self.run_cli(
                self.model_path, "--config", str(spec), "--granularity", "target",
                "--plan-only", "--output", str(output),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("deployable=false", result.stdout)
            self.assertEqual({path.name for path in output.iterdir()}, {
                "communication-plan.json", "output-manifest.json", "partition-graph.json",
                "partition-spec.json", "validation-report.json",
            })
        raw = (first / "communication-plan.json").read_bytes()
        self.assertEqual(raw, (second / "communication-plan.json").read_bytes())
        plan = json.loads(raw)
        self.assertEqual(plan["schema_version"], 3)
        self.assertEqual(plan["granularity"], "target")
        self.assertFalse(plan["deployable"])
        call, = plan["calls"]
        self.assertEqual(set(call), {
            "id", "caller", "callee", "nodes", "inputs", "outputs",
            "control_inputs", "control_outputs",
        })
        manifest = json.loads((first / "output-manifest.json").read_bytes())
        self.assertEqual(manifest["split_granularity"], "target")
        self.assertNotIn("custom_ops", manifest)
        self.assertEqual(manifest["communication"]["call_ids"], [call["id"]])
        self.assertNotIn("op_names", manifest["communication"])
        self.assertFalse(manifest["states"]["models_generated"])

    def test_target_granularity_writes_both_sides_from_the_description(self):
        spec = self._write_default_spec()
        # The description sits next to the model, where the CLI looks for it.
        write_call_op_spec(self.directory)
        first = self.directory / "out-target-models"
        second = self.directory / "out-target-models-repeat"
        for output in (first, second):
            result = self.run_cli(
                self.model_path, "--config", str(spec), "--granularity", "target",
                "--call-option", "gpu=8", "--output", str(output),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("deployable=false", result.stdout)
            self.assertEqual({path.name for path in output.iterdir()}, {
                "cpu", "gpu", "communication-plan.json", "output-manifest.json",
                "partition-graph.json", "partition-spec.json", "validation-report.json",
            })
            for side in ("cpu", "gpu"):
                self.assertEqual(
                    {path.name for path in (output / side).iterdir()},
                    {"saved_model.pb", SPEC.io_file.filename},
                )
        for name in ("cpu/saved_model.pb", "gpu/saved_model.pb", "cpu/io.json",
                     "gpu/io.json", "communication-plan.json", "output-manifest.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)

        call, = json.loads((first / "communication-plan.json").read_bytes())["calls"]
        call_node = SPEC.call_op.node_name_prefix + call["id"]
        caller = _nodes(first / "cpu" / "saved_model.pb")
        self.assertEqual([name for name in caller if name.startswith("gpu/")], [])
        self.assertEqual(caller[call_node].op, SPEC.call_op.op_type)
        option = next(item.name for item in SPEC.call_op.attributes if item.source == "option")
        self.assertEqual(caller[call_node].attr[option].i, 8)
        callee = _nodes(first / "gpu" / "saved_model.pb")
        self.assertEqual([name for name in callee if name.startswith("cpu/")], [])
        self.assertIn(SPEC.entry.head.name, callee)
        io_file = json.loads((first / "gpu" / SPEC.io_file.filename).read_bytes())
        self.assertEqual(io_file["feed"], [f"{SPEC.entry.head.name}:0"])

        manifest = json.loads((first / "output-manifest.json").read_bytes())
        self.assertFalse(manifest["deployable"])
        self.assertEqual(manifest["communication"]["kind"], "target")
        self.assertEqual(manifest["communication"]["call_ids"], [call["id"]])
        self.assertEqual(manifest["communication"]["op_names"], [call_node])
        self.assertTrue(manifest["communication"]["states"]["communication_validated"])
        self.assertIn(
            "call nodes written from the operator description replace "
            "cross-target Placeholder inputs",
            manifest["notes"],
        )

    def test_target_writes_derived_inputs_on_the_caller_only(self):
        spec = self._write_default_spec()
        write_call_op_spec(self.directory, Path(__file__).parent / "fixtures/callcontract/derived-target.json")
        output = self.directory / "out-derived"
        result = self.run_cli(
            self.model_path, "--config", str(spec), "--granularity", "target",
            "--output", str(output),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("deployable=false", result.stdout)
        call, = json.loads((output / "communication-plan.json").read_bytes())["calls"]
        self.assertEqual(len(call["inputs"]), 1)
        caller = _nodes(output / "cpu" / "saved_model.pb")
        node = caller["unit/call/" + call["id"]]
        self.assertEqual(list(node.input), ["unit/select:0", "input:0"])
        self.assertEqual(list(node.attr["Fields"].list.s), [b"extent", b"input_0"])
        self.assertEqual(list(node.attr["InTypes"].list.type), [3, 1])
        callee = _nodes(output / "gpu" / "saved_model.pb")
        self.assertNotIn("unit/select", callee)
        self.assertEqual(list(callee["unit/read"].attr["Fields"].list.s), [b"input_0@other"])
        self.assertEqual(callee["gpu/gemm"].input[0], "unit/read:0")

    def test_target_granularity_refuses_to_guess_the_call_operator(self):
        spec = self._write_default_spec()
        output = self.directory / "out-without-description"
        result = self.run_cli(
            self.model_path, "--config", str(spec), "--granularity", "target",
            "--call-option", "gpu=8", "--output", str(output),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("[annc] error: main:", result.stderr)
        self.assertIn("operator description is missing", result.stderr)
        self.assertIn("callcontract/target.json", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse(output.exists())

    def test_target_granularity_requires_every_call_option(self):
        spec = self._write_default_spec()
        write_call_op_spec(self.directory)
        output = self.directory / "out-without-option"
        result = self.run_cli(
            self.model_path, "--config", str(spec), "--granularity", "target",
            "--output", str(output),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("target 'gpu' has no caller-supplied integer", result.stderr)
        self.assertFalse(output.exists())

    def test_missing_signature_fails_before_output(self):
        model_path = write_model(
            self.directory, ACYCLIC_PIPELINE, name="unsigned.pb"
        )
        spec_path = self._write_default_spec(model_path)
        output = self.directory / "out-unsigned"
        result = self.run_cli(
            model_path,
            "--config",
            str(spec_path),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires serving_default or exactly one SignatureDef", result.stderr)
        self.assertFalse(output.exists())

    def test_removed_communication_option_is_rejected(self):
        spec_path = self._write_default_spec()
        output = self.directory / "out-old-option"
        result = self.run_cli(
            self.model_path,
            "--config",
            str(spec_path),
            "--communication",
            str(self.directory / "old-communication.json"),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments", result.stderr)
        self.assertFalse(output.exists())


    def test_three_target_config_is_deferred_without_static_fallback(self):
        from annc_partition.reader import SavedModelReader

        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/x", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "gpu/y", "op": "Identity", "inputs": ["cpu/x"],
             "attrs": {"T": 1}},
            {"name": "npu/z", "op": "Identity", "inputs": ["gpu/y"],
             "attrs": {"T": 1}},
        ]
        model_path = write_inference_model(self.directory, nodes, name="three.pb")
        model = SavedModelReader().read(model_path)
        spec_path = self.directory / "three.json"
        spec_path.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256, "tags": ["serve"]},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [
                                {"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}
                            ]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [
                                {"kind": "scope", "id": "gpu"}
                            ]}]},
                            {"id": "npu", "machine_id": "npu", "devices": [{"device_id": "npu", "units": [
                                {"kind": "scope", "id": "npu"}
                            ]}]},
                        ],
                        "host": "cpu",

                    },
                }
            )
        )
        output = self.directory / "out-three"
        result = self.run_cli(
            model_path, "--config", str(spec_path), "--output", str(output)
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("supports exactly two targets", result.stderr)
        self.assertFalse(output.exists())


    def test_legacy_remote_spec_is_rejected(self):
        spec_path = self._write_default_spec()
        payload = json.loads(spec_path.read_text())
        payload["partition"]["remote"] = ["device/compute"]
        spec_path.write_text(json.dumps(payload))
        output = self.directory / "out-remote"
        result = self.run_cli(
            self.model_path,
            "--config",
            str(spec_path),
            "--output",
            str(output),
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown partition fields", result.stderr)
        self.assertFalse(output.exists())


    def test_invalid_candidate_reports_validation_errors(self):
        from annc_partition.reader import SavedModelReader

        nodes = [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            {"name": "cpu/a1", "op": "Identity", "inputs": ["input"],
             "attrs": {"T": 1}},
            {"name": "cpu/a2", "op": "AddV2", "inputs": ["cpu/a1", "gpu/b2"],
             "attrs": {"T": 1}},
            {"name": "gpu/b1", "op": "Identity", "inputs": ["cpu/a1"],
             "attrs": {"T": 1, "_class": [b"loc:@cpu/a1"]}},
            {"name": "gpu/b2", "op": "Identity", "inputs": ["gpu/b1"],
             "attrs": {"T": 1}},
        ]
        cyclic = write_inference_model(self.directory, nodes, name="cycle.pb")
        model = SavedModelReader().read(cyclic)
        spec_path = self.directory / "cycle-spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "schema_version": 6,
                    "model": {"graph_sha256": model.sha256},
                    "partition": {
                        "targets": [
                            {"id": "cpu", "machine_id": "cpu", "devices": [{"device_id": "cpu", "units": [{"kind": "node", "id": "input"}, {"kind": "scope", "id": "cpu"}]}]},
                            {"id": "gpu", "machine_id": "gpu", "devices": [{"device_id": "gpu", "units": [
                                {"kind": "scope", "id": "gpu"}
                            ]}]},
                        ],
                        "host": "cpu",

                    },
                }
            )
        )
        result = self.run_cli(
            cyclic, "--config", str(spec_path), "-o", str(self.directory / "cycle-out"), "-v"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("[annc] error: main:", result.stderr)
        self.assertIn("colocation_cut", result.stderr)
        self.assertIn("[annc] info: main: {", result.stderr)


if __name__ == "__main__":
    unittest.main()
