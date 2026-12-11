"""Direct real-parent scopes used to construct immutable hard units."""
from __future__ import annotations

from collections import defaultdict


class ScopeTree:
    """Index whole direct scopes without fragment or descendant aggregation."""

    def __init__(self, view, compute):
        direct = defaultdict(list)
        for name in sorted(compute):
            direct[self.real_parent(view, name)].append(name)
        self.direct = {path: tuple(names) for path, names in sorted(direct.items())}

    @staticmethod
    def real_parent(view, name):
        """Stop at the first namespace prefix occupied by an original node."""
        parts = name.split("/")
        parent = ""
        for index in range(1, len(parts)):
            prefix = "/".join(parts[:index])
            if prefix in view.nodes:
                return parent
            parent = prefix
        return parent

    def base_scopes(self):
        """Return whole direct scopes, retaining virtual-root singletons."""
        result = []
        for path, names in sorted(self.direct.items()):
            if not path:
                result.extend(("", (name,)) for name in names)
            elif names:
                result.append((path, names))
        return tuple(result)
