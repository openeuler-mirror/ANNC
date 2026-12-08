"""Model reading module: SavedModel protobuf to in-memory facts."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ModelReadError(RuntimeError):
    """Raised when a SavedModel protobuf cannot be read."""


@dataclass(frozen=True)
class SavedModelFile:
    """Facts extracted from one SavedModel protobuf file."""

    path: str
    sha256: str
    size_bytes: int
    tensorflow_version: str
    schema_version: int
    meta_graph_count: int
    meta_graph_index: int
    tags: tuple[str, ...]
    signature_count: int
    function_count: int
    graph_def: Any
    meta_graph: Any
    _data: bytes = field(repr=False, compare=False)

    @property
    def serialized_bytes(self) -> bytes:
        """Bytes for this snapshot, including any pruning applied to it."""
        return self._data

    def copy_saved_model(self) -> Any:
        """Return an independent SavedModel parsed from the original bytes."""
        return SavedModelReader._decode(self._data, self.path)

    def copy_meta_graph(self) -> Any:
        """Return the selected MetaGraph from an independent SavedModel copy."""
        return self.copy_saved_model().meta_graphs[self.meta_graph_index]


class SavedModelReader:
    """Reads a SavedModel protobuf file without loading or executing the graph."""

    def read(
        self, path: str, *, tags: Collection[str] | None = None
    ) -> SavedModelFile:
        model_path = Path(path)
        if not model_path.is_file():
            raise ModelReadError(f"{path}: file not found")
        try:
            data = model_path.read_bytes()
        except OSError as exc:
            raise ModelReadError(f"{path}: cannot read file ({exc})") from exc

        saved_model = self._decode(data, path)
        meta_graph_index = self._select_meta_graph(saved_model, path, tags)
        meta = saved_model.meta_graphs[meta_graph_index]
        if not meta.graph_def.node:
            raise ModelReadError(
                f"{path}: MetaGraphDef has no nodes; GraphDef-only input is "
                "not supported"
            )

        file = SavedModelFile(
            path=str(model_path),
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            tensorflow_version=self._tensorflow_version(),
            schema_version=saved_model.saved_model_schema_version,
            meta_graph_count=len(saved_model.meta_graphs),
            meta_graph_index=meta_graph_index,
            tags=tuple(meta.meta_info_def.tags),
            signature_count=len(meta.signature_def),
            function_count=len(meta.graph_def.library.function),
            graph_def=meta.graph_def,
            meta_graph=meta,
            _data=data,
        )
        logger.info("read %s: %d nodes", file.path, len(file.graph_def.node))
        logger.debug(
            "selected MetaGraph index=%d tags=%s schema=%d tf=%s "
            "signatures=%d functions=%d",
            file.meta_graph_index,
            ",".join(file.tags) or "-",
            file.schema_version,
            file.tensorflow_version,
            file.signature_count,
            file.function_count,
        )
        return file

    @staticmethod
    def _decode(data: bytes, path: str) -> Any:
        saved_model_pb2, decode_error = SavedModelReader._proto_modules()
        saved_model = saved_model_pb2.SavedModel()
        try:
            saved_model.ParseFromString(data)
        except decode_error as exc:
            raise ModelReadError(
                f"{path}: not a SavedModel protobuf ({exc})"
            ) from exc
        return saved_model

    @staticmethod
    def _select_meta_graph(
        saved_model: Any, path: str, tags: Collection[str] | None
    ) -> int:
        if not saved_model.meta_graphs:
            raise ModelReadError(
                f"{path}: no MetaGraphDef; GraphDef-only input is not supported "
                "in the spike"
            )
        if tags is None:
            if len(saved_model.meta_graphs) != 1:
                raise ModelReadError(
                    f"{path}: multiple MetaGraphDefs; select one with tags"
                )
            return 0

        if isinstance(tags, str):
            raise ModelReadError(
                f"{path}: tags must be a collection of strings, not a single string"
            )
        requested_tags = frozenset(tags)
        matches = [
            index
            for index, meta in enumerate(saved_model.meta_graphs)
            if frozenset(meta.meta_info_def.tags) == requested_tags
        ]
        if not matches:
            raise ModelReadError(
                f"{path}: no MetaGraphDef matches tags {sorted(requested_tags)}"
            )
        if len(matches) > 1:
            raise ModelReadError(
                f"{path}: ambiguous MetaGraphDef tags {sorted(requested_tags)}; "
                f"matched indexes {matches}"
            )
        return matches[0]

    @staticmethod
    def _proto_modules() -> tuple[Any, type[Exception]]:
        try:
            from google.protobuf.message import DecodeError
            from tensorflow.core.protobuf import saved_model_pb2
        except ImportError as exc:
            raise ModelReadError(
                "TensorFlow 2.20 is required for inspect; install with "
                'pip install -e ".[tf]"'
            ) from exc
        return saved_model_pb2, DecodeError

    @staticmethod
    def _tensorflow_version() -> str:
        import tensorflow as tf

        return tf.__version__
