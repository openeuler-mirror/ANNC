"""Check call scheduling at each granularity after static validation."""

import tempfile
import unittest
from pathlib import Path

from annc_partition.common.errors import CommunicationCapabilityError
from annc_partition.communication import plan_communication
from annc_partition.granularity import DEFAULT_GRANULARITY, SplitGranularity
from annc_partition.partition import GraphPartitioner, PartitionUnitSpec
from annc_partition.reader import SavedModelReader
from tests.partition_fixtures import complete_spec, fixture_hardware

try:
    import tensorflow  # noqa: F401
except ImportError:
    HAS_TF = False
else:
    HAS_TF = True
    from tests.helpers import write_inference_model


def _identity(name, *inputs):
    return {"name": name, "op": "Identity", "inputs": list(inputs), "attrs": {"T": 1}}


class GranularityDefaultsTests(unittest.TestCase):
    def test_default_granularity_is_region(self):
        self.assertIs(DEFAULT_GRANULARITY, SplitGranularity.REGION)


@unittest.skipUnless(HAS_TF, "TensorFlow is not installed")
class CommunicationGranularityTests(unittest.TestCase):
    def _split(self, *nodes):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        model = SavedModelReader().read(write_inference_model(Path(directory.name), [
            {"name": "input", "op": "Placeholder", "attrs": {"dtype": 1}},
            *nodes,
        ]))
        spec = complete_spec(model, {"cpu": (), "gpu": (PartitionUnitSpec("scope", "gpu"),)})
        partitioner = GraphPartitioner(hardware=fixture_hardware(("cpu", "gpu")))
        return model, partitioner.design(model, config_path=spec)

    def test_reentry_works_with_two_regions_but_not_one_target_call(self):
        model, validated = self._split(
            _identity("gpu/a", "input"),
            _identity("cpu/mid", "gpu/a"),
            _identity("gpu/b", "cpu/mid"),
            _identity("cpu/out", "gpu/b"),
        )
        self.assertEqual(len(plan_communication(model, validated).calls), 2)
        with self.assertRaisesRegex(CommunicationCapabilityError, "depends on its own output"):
            plan_communication(model, validated, granularity=SplitGranularity.TARGET)

    def test_host_shortcut_does_not_block_a_target_call(self):
        model, validated = self._split(
            _identity("cpu/pre", "input"),
            _identity("gpu/a", "cpu/pre"),
            {"name": "cpu/out", "op": "AddV2", "inputs": ["cpu/pre", "gpu/a"],
             "attrs": {"T": 1}},
        )
        plan = plan_communication(model, validated, granularity=SplitGranularity.TARGET)
        self.assertEqual(len(plan.calls), 1)

    def test_target_call_follows_control_dependencies(self):
        cases = {
            "control input": (
                _identity("cpu/mid", "gpu/a"),
                _identity("gpu/b", "input", "^cpu/mid"),
            ),
            "control output": (
                _identity("cpu/mid", "input", "^gpu/a"),
                _identity("gpu/b", "cpu/mid"),
            ),
            "host control": (
                _identity("cpu/mid", "gpu/a"),
                _identity("cpu/pre", "input", "^cpu/mid"),
                _identity("gpu/b", "cpu/pre"),
            ),
        }
        for edge, nodes in cases.items():
            with self.subTest(edge=edge):
                model, validated = self._split(_identity("gpu/a", "input"), *nodes)
                with self.assertRaisesRegex(
                    CommunicationCapabilityError, "depends on its own output"
                ):
                    plan_communication(model, validated, granularity=SplitGranularity.TARGET)


if __name__ == "__main__":
    unittest.main()
