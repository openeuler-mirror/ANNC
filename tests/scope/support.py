"""Small protobuf fixtures shared by Scope analysis tests."""
from pathlib import Path
import tempfile
import unittest

from annc_partition.reader import SavedModelReader
from annc_partition.reader.graph import GraphView
from tests.helpers import write_model


def node(name, op, *inputs, **attrs):
    return {"name": name, "op": op, "inputs": inputs, "attrs": {"T": 1, **attrs}}


class ScopeModelTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def model(self, nodes):
        return SavedModelReader().read(write_model(self.path, nodes))

    @staticmethod
    def graph(model):
        return GraphView.from_graph_def(model.graph_def)
