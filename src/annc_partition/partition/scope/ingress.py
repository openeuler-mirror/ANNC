"""Request-entry placement facts returned by the Scope planner."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestIngress:
    inputs: tuple[str, ...]
    prefix_nodes: tuple[str, ...]
    device_id: str
