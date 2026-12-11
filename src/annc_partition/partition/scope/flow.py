"""Tensor hyperedges and residual-flow primitives for the joint Scope cut."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
import re


_TENSOR = re.compile(r'[^\s:^]+:(?:0|[1-9][0-9]*)\Z')


def _keys(values: Iterable[str], subject: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f'{subject} must be an iterable of variable keys, not text')
    items = tuple(values)
    for key in items:
        if not isinstance(key, str):
            raise TypeError(f'{subject} keys must be strings')
        if not key or key.strip() != key:
            raise ValueError(f'{subject} keys must be nonempty without outer whitespace')
    return items


@dataclass(frozen=True)
class TensorHyperedge:
    """One canonical producer:port and its producer/consumer variable keys.

    ``tensor`` names the original output, not a variable. ``pins`` must contain
    its producer's variable and every consumer variable; that mapping is a caller
    fact and cannot be inferred from the output name after unit grouping. Repeated
    records with the same tensor are unioned by the solver and charged only once.
    Distinct output ports are distinct events even when their pins are identical.
    """

    tensor: str
    pins: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, str):
            raise TypeError('tensor must be a canonical producer:port string')
        if not _TENSOR.fullmatch(self.tensor):
            raise ValueError('tensor must be a canonical producer:nonnegative-port string')
        pins = tuple(sorted(set(_keys(self.pins, 'pins'))))
        if not pins:
            raise ValueError('a tensor hyperedge must have at least one pin')
        object.__setattr__(self, 'pins', pins)


@dataclass
class _Arc:
    target: int
    reverse: int
    capacity: int


def _add_arc(network: list[list[_Arc]], source: int, target: int, capacity: int) -> None:
    forward = _Arc(target, len(network[target]), capacity)
    reverse = _Arc(source, len(network[source]), 0)
    network[source].append(forward)
    network[target].append(reverse)


def _levels(network: list[list[_Arc]], source: int) -> list[int]:
    levels = [-1] * len(network)
    levels[source] = 0
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for arc in network[current]:
            if arc.capacity > 0 and levels[arc.target] < 0:
                levels[arc.target] = levels[current] + 1
                queue.append(arc.target)
    return levels


def _maximum_flow(network: list[list[_Arc]], source: int, sink: int, hard: int) -> int:
    """Dinic blocking paths with explicit stacks, including on long graphs."""
    total = 0
    while True:
        levels = _levels(network, source)
        if levels[sink] < 0:
            return total
        cursor = [0] * len(network)
        while True:
            vertices = [source]
            path: list[tuple[int, int]] = []
            while vertices and vertices[-1] != sink:
                current = vertices[-1]
                while cursor[current] < len(network[current]):
                    arc = network[current][cursor[current]]
                    if arc.capacity > 0 and levels[arc.target] == levels[current] + 1:
                        path.append((current, cursor[current]))
                        vertices.append(arc.target)
                        break
                    cursor[current] += 1
                else:
                    levels[current] = -1
                    vertices.pop()
                    if path:
                        previous, _ = path.pop()
                        cursor[previous] += 1
            if not vertices:
                break
            amount = min(network[current][index].capacity for current, index in path)
            for current, index in path:
                arc = network[current][index]
                arc.capacity -= amount
                network[arc.target][arc.reverse].capacity += amount
            total += amount
            if total >= hard:
                return total
