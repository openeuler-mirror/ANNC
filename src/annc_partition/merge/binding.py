"""Bind a manual split spec to merged bytes and atomically persist its hash."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import stat
import tempfile

from annc_partition.merge.contract import MergeError
from annc_partition.spec import PartitionSpec, spec_from_payload

logger = logging.getLogger(__name__)


def bind_partition_config(path: str, merged_sha256: str) -> PartitionSpec:
    """Validate an in-memory hash-bound spec, then replace only its JSON hash.

    Called only after a successful merge. Other fields retain their decoded
    values; formatting is normalised when the hash needs updating. A later
    partition failure deliberately does not roll back this completed binding.
    """
    target = Path(path)
    if target.is_symlink():
        raise MergeError(f"merge_spec_binding: {path}: symlinked config is not supported")
    original = target.read_bytes()

    def unique_keys(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant {value}")

    try:
        payload = json.loads(
            original.decode("utf-8"), object_pairs_hook=unique_keys,
            parse_constant=invalid_constant,
        )
    except (UnicodeError, ValueError) as exc:
        raise MergeError(f"merge_spec_binding: {path}: invalid JSON ({exc})") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise MergeError(f"merge_spec_binding: {path}: config must contain a model object")
    previous = payload["model"].get("graph_sha256")
    payload["model"]["graph_sha256"] = merged_sha256
    # Keep strict validation of every other field; do not write invalid rules.
    spec = spec_from_payload(payload, source=path, base_dir=target.parent)
    if previous == merged_sha256:
        return spec
    data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    mode = stat.S_IMODE(target.stat().st_mode)
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}-", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        if target.read_bytes() != original:
            raise MergeError(f"merge_spec_binding: {path}: config changed concurrently; refusing to overwrite")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    logger.warning("bound partition config %s to merged model SHA256 %s", path, merged_sha256)
    return spec
