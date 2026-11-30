"""Serve one callee container from a deployment config and communication plan."""

from __future__ import annotations

import argparse
import logging

from annc_partition.common import log
from annc_partition.communication.plan import CommunicationPlan
from annc_partition.communication.runtime.callee import RemoteExecutionService
from annc_partition.communication.runtime.config import load_deployment_config

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m annc_partition.communication.runtime",
        description="Serve the callee calls registered in a communication plan.",
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="deployment JSON with target, callee listen address and paths",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase log detail",
    )
    args = parser.parse_args(argv)
    log.configure(args.verbose)
    try:
        config = load_deployment_config(args.config)
        if config.callee is None:
            raise RuntimeError(
                f"{args.config}: target {config.target!r} has no callee section"
            )
        plan = CommunicationPlan.from_bytes(config.plan_path().read_bytes())
        if not any(call.callee == config.target for call in plan.calls):
            raise RuntimeError(
                f"target {config.target!r} is not a callee in the plan"
            )
        service = RemoteExecutionService(plan, config)
        service.load()
        service.start()
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    try:
        service.serve_after_start()
    except KeyboardInterrupt:
        pass
    finally:
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
