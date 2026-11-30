"""Deterministic console logging and the single stdout result channel."""

from __future__ import annotations

import logging
import sys
from typing import TextIO

LOGGER_NAME = "annc_partition"
PREFIX = "[annc]"
_HANDLER_MARKER = "_annc_partition_handler"


class _ConsoleFormatter(logging.Formatter):
    """Render deterministic, prefixed lines without timestamps or process ids."""

    def format(self, record: logging.LogRecord) -> str:
        name = record.name
        if name.startswith(f"{LOGGER_NAME}."):
            name = name[len(LOGGER_NAME) + 1 :]
        prefix = f"{PREFIX} {record.levelname.lower()}: {name}: "
        lines = (record.getMessage() or "").splitlines() or [""]
        if record.exc_info:
            lines.extend(self.formatException(record.exc_info).splitlines())
        return "\n".join(f"{prefix}{line}" for line in lines)


def configure(verbosity: int = 0, *, stream: TextIO | None = None) -> None:
    """Attach exactly one package-scoped handler; never touch the root logger."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if isinstance(handler, logging.NullHandler) or getattr(
            handler, _HANDLER_MARKER, False
        ):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    setattr(handler, _HANDLER_MARKER, True)
    handler.setFormatter(_ConsoleFormatter())
    logger.addHandler(handler)
    logger.setLevel(_level(verbosity))
    logger.propagate = False


def emit_result(text: str) -> None:
    """Write result lines to stdout; logging never owns result output."""
    for line in (text or "").splitlines() or [""]:
        print(f"{PREFIX} {line}", file=sys.stdout, flush=True)


def _level(verbosity: int) -> int:
    if verbosity >= 2:
        return logging.DEBUG
    if verbosity == 1:
        return logging.INFO
    return logging.WARNING
