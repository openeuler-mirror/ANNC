"""Soft scope merges preserve complete hard units and can be undone."""
from annc_partition.partition.scope import OpAffinity, analyze_hard_units
from annc_partition.partition.scope.coarsening import coarsen_units

from .support import ScopeModelTestCase, node


class ScopeCoarseningTests(ScopeModelTestCase):
    def analyze(self, nodes):
        return analyze_hard_units(self.model(nodes), OpAffinity.load())

    @staticmethod
    def memberships(forest):
        return {frozenset(group.units): group.direction for group in forest.groups}

    def test_cross_scope_hard_unit_absorbs_neutral_siblings_and_expands(self):
        original = self.analyze([node('P/a/A', 'MatMul'),
                                 node('Q/c/C', 'Identity', '^P/a/A'),
                                 node('P/e/E', 'Identity', 'P/a/A'),
                                 node('Q/f/F', 'Identity', 'Q/c/C'),
                                 node('outside/x', 'GatherV2')])
        forest = coarsen_units(original)
        merged = next(group for group in forest.groups if len(group.units) > 1)
        self.assertEqual(set(merged.units), {unit.key for unit in original.units
                                             if 'outside/x' not in unit.members})
        self.assertEqual(merged.direction, 'gpu')
        self.assertEqual(len(forest.groups), 2)
        self.assertEqual(forest.expand(), original.units)

    def test_original_mixed_hint_cannot_be_hidden_by_a_scope_slice(self):
        original = self.analyze([node('P/a/A', 'GatherV2'),
                                 node('Q/c/C', 'MatMul', '^P/a/A'),
                                 node('P/e/E', 'GatherV2'), node('Q/f/F', 'MatMul')])
        forest = coarsen_units(original)
        self.assertEqual(len(forest.groups), 3)
        self.assertFalse(forest.merges)

    def test_competing_scope_order_chooses_different_reversible_merges(self):
        original = self.analyze([node('P/a/A', 'Identity'),
                                 node('Q/c/C', 'Identity', '^P/a/A'),
                                 node('P/e/E', 'GatherV2'), node('Q/f/F', 'MatMul')])
        forward = coarsen_units(original)
        backward = coarsen_units(original, order='reverse')
        self.assertNotEqual(self.memberships(forward), self.memberships(backward))
        self.assertEqual(next(group.direction for group in forward.groups
                              if len(group.units) > 1), 'cpu')
        self.assertEqual(next(group.direction for group in backward.groups
                              if len(group.units) > 1), 'gpu')
        self.assertEqual(forward.expand(), original.units)
        self.assertEqual(backward.expand(), original.units)

    def test_new_hint_revisits_previously_neutral_scope_request(self):
        original = self.analyze([node('P/deep/a/A', 'Identity'),
                                 node('Q/a/A', 'Identity', '^P/deep/a/A'),
                                 node('P/deep/b/B', 'Identity'), node('Q/g/G', 'MatMul')])
        forest = coarsen_units(original)
        self.assertEqual(len(forest.groups), 1)
        self.assertEqual(len(forest.groups[0].units), 3)
        self.assertEqual(forest.groups[0].direction, 'gpu')
        self.assertEqual(forest.expand(), original.units)

    def test_neutral_groups_and_root_singletons_do_not_create_soft_merges(self):
        original = self.analyze([node('gpu', 'MatMul'), node('neutral', 'Identity'),
                                 node('work/a/x', 'Identity'), node('work/b/x', 'Identity')])
        forest = coarsen_units(original)
        self.assertEqual(len(forest.groups), 4)
        self.assertFalse(forest.merges)
