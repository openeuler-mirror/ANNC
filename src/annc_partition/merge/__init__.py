"""Explicit, static composition of two manually partitioned SavedModels."""

from annc_partition.merge.contract import MergeError
from annc_partition.merge.merge import merge_models
from annc_partition.merge.binding import bind_partition_config

__all__ = ["MergeError", "merge_models", "bind_partition_config"]
