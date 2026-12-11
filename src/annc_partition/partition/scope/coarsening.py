"""Reversible scope proposals over immutable, complete hard units.

Original scope ancestry proposes overlaps; it does not assign a unique parent
to a hard unit.  The resulting merge forest, in contrast, covers every input
unit exactly once and records the actual groups consumed by each merge.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from annc_partition.common.errors import PartitionSpecError

if TYPE_CHECKING:
    from .analysis import ScopeAnalysis, SelectedUnit


@dataclass(frozen=True)
class UnitHintEvidence:
    """The original unit's evidence, never an inherited group direction."""

    unit: str
    preference: str
    reason: str
    hints: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class CoarseningGroup:
    """One forest node; leaves reference one original unit by key."""

    key: str
    units: tuple[str, ...]
    direction: str | None
    children: tuple[CoarseningGroup, ...] = ()
    source_scope: str | None = None
    source_units: tuple[str, ...] = ()
    hint_evidence: tuple[UnitHintEvidence, ...] = ()
    hard_domain_status: str = 'pending'


@dataclass(frozen=True)
class CoarseningAttempt:
    """A fixed scope request and the complete current groups it touched."""

    source_scope: str
    source_units: tuple[str, ...]
    units: tuple[str, ...]
    children: tuple[CoarseningGroup, ...]
    direction: str | None
    reason: str
    hint_evidence: tuple[UnitHintEvidence, ...]
    hard_domain_status: str = 'pending'


@dataclass(frozen=True)
class CoarseningForest:
    """Current roots, successful merges, and the bounded request history."""

    groups: tuple[CoarseningGroup, ...]
    merges: tuple[CoarseningGroup, ...]
    attempts: tuple[CoarseningAttempt, ...]
    order: str
    _original_units: tuple[SelectedUnit, ...] = field(repr=False, compare=False)

    def expand(self) -> tuple[SelectedUnit, ...]:
        """Undo every soft merge and return the original units and order.

        Expansion is a read-only traversal of actual children.  It does not
        rerun scope requests or feed group directions into the input units.
        """
        leaves = set()
        pending = list(self.groups)
        while pending:
            group = pending.pop()
            if group.children:
                pending.extend(group.children)
            else:
                leaves.update(group.units)
        return tuple(unit for unit in self._original_units if unit.key in leaves)


def _direction(evidence):
    hints = set()
    for original in evidence:
        if original.reason == 'mixed_hints':
            hints.update(('cpu', 'gpu'))
        elif original.preference in {'cpu', 'gpu'}:
            hints.add(original.preference)
    if len(hints) == 1:
        return next(iter(hints)), None
    return None, 'mixed_hints' if hints else 'no_hint'


def coarsen_units(analysis: ScopeAnalysis, *, order: str = 'deepest_first') -> CoarseningForest:
    """Merge complete groups along every original nonempty scope ancestry.

    ``deepest_first`` sorts by decreasing scope depth, then lexical path.
    ``reverse`` reverses that complete ordering to expose competition between
    soft proposals; neither ordering claims an optimal coarsening.  Successful
    merges requeue affected requests once, after the existing pending queue.
    There are at most n-1 successful merges and at most m*n request visits for
    n input units and m scope requests (m visits when n is zero).

    Synthetic root ancestry never proposes a global merge.  No graph
    contraction, SCC/DAG restriction, arbitrary size cap, or device fact is
    introduced.  Hardware checks remain pending without supplied hard facts.
    """
    if order not in {'deepest_first', 'reverse'}:
        raise ValueError(f'coarsening order must be deepest_first or reverse: {order!r}')
    original_units = tuple(analysis.units)
    by_key = {unit.key: unit for unit in original_units}
    if len(by_key) != len(original_units):
        raise PartitionSpecError('scope coarsening: input unit keys must be unique')

    evidence = {}
    sources = defaultdict(set)
    unit_sources = defaultdict(set)
    current = {}
    owner = {}
    for key, unit in sorted(by_key.items()):
        if unit.preference not in {'cpu', 'gpu', 'unknown'}:
            raise PartitionSpecError(f'scope coarsening: invalid affinity for {key}')
        reason = unit.hint_reason
        if unit.preference == 'unknown' and reason not in {'no_hint', 'mixed_hints'}:
            raise PartitionSpecError(f'scope coarsening: missing unknown hint reason for {key}')
        own_evidence = UnitHintEvidence(key, unit.preference, reason, tuple(unit.hint_evidence))
        evidence[key] = own_evidence
        direction, _ = _direction((own_evidence,))
        leaf = CoarseningGroup(key, (key,), direction, hint_evidence=(own_evidence,))
        current[key] = owner[key] = leaf
        for scope in unit.source_scopes:
            # Root direct nodes are separate base units, not one empty scope.
            while scope:
                sources[scope].add(key)
                unit_sources[key].add(scope)
                scope = scope.rsplit('/', 1)[0] if '/' in scope else ''

    paths = sorted(sources, key=lambda path: (-path.count('/'), path),
                   reverse=order == 'reverse')
    rank = {path: index for index, path in enumerate(paths)}
    pending = deque(paths)
    scheduled = set(paths)
    attempts, merges = [], []
    serial = 0
    while pending:
        scope = pending.popleft()
        scheduled.remove(scope)
        source_units = tuple(sorted(sources[scope]))
        children_by_key = {owner[key].key: owner[key] for key in source_units}
        children = tuple(sorted(children_by_key.values(), key=lambda group: group.units))
        keys = tuple(sorted(key for child in children for key in child.units))
        original_evidence = tuple(evidence[key] for key in keys)
        direction, reason = _direction(original_evidence)
        if len(children) < 2:
            reason = 'fewer_than_two_groups'
        elif direction is not None:
            reason = 'merged'
        attempts.append(CoarseningAttempt(scope, source_units, keys, children,
                                           direction, reason, original_evidence))
        if reason != 'merged':
            continue

        serial += 1
        group_key = f'coarse:{serial:06d}'
        while group_key in by_key:
            serial += 1
            group_key = f'coarse:{serial:06d}'
        group = CoarseningGroup(group_key, keys, direction, children, scope,
                                source_units, original_evidence)
        for child in children:
            del current[child.key]
        current[group.key] = group
        for key in keys:
            owner[key] = group
        merges.append(group)

        affected = set().union(*(unit_sources[key] for key in keys))
        for path in sorted(affected - scheduled, key=rank.__getitem__):
            pending.append(path)
            scheduled.add(path)

    groups = tuple(sorted(current.values(), key=lambda group: group.units))
    return CoarseningForest(groups, tuple(merges), tuple(attempts), order, original_units)
