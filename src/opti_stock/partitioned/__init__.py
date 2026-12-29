"""
Out-of-core Hive-partitioned storage and execution framework (`opti_stock.partitioned`).

Provides a cloud-extensible :class:`StorageBackend` abstraction (local disk out of the box,
trivially extensible to Google Cloud Storage ``gs://``), :class:`HiveDataset` for streaming
Hive-style Parquet partitioning and single-partition reads, :class:`PartitionedWorkspace`
for standardized run layouts and checkpoints, and :class:`PartitionedPipelineRunner` for
running training, inference/DDLT, newsvendor optimization, and inventory simulation with
memory bounded by one partition at a time.
"""
from opti_stock.partitioned.hive import (
    HiveDataset,
    PartitionKey,
    normalize_partition_key,
    partition_key_to_dict,
    partition_key_to_relpath,
    partition_key_to_slug,
)
from opti_stock.partitioned.runner import (
    PartitionContext,
    PartitionResult,
    PartitionedPipelineRunner,
    PartitionedRunSummary,
    shard_partitions,
)
from opti_stock.partitioned.storage import (
    LocalStorageBackend,
    StorageBackend,
    register_storage_backend,
    registered_storage_backends,
    resolve_storage_backend,
)
from opti_stock.partitioned.workspace import PartitionedWorkspace

__all__ = [
    "HiveDataset",
    "LocalStorageBackend",
    "PartitionContext",
    "PartitionKey",
    "PartitionResult",
    "PartitionedPipelineRunner",
    "PartitionedRunSummary",
    "PartitionedWorkspace",
    "StorageBackend",
    "normalize_partition_key",
    "partition_key_to_dict",
    "partition_key_to_relpath",
    "partition_key_to_slug",
    "register_storage_backend",
    "registered_storage_backends",
    "resolve_storage_backend",
    "shard_partitions",
]
