"""
Partitioned run workspace (`opti_stock.partitioned.workspace`).

Manages the standardized directory/bucket layout shared by local out-of-core execution
and future GCS/Cloud Batch distributed runs:

::

    <root_uri>/
      manifest.json
      broadcast/
        calendar.parquet
        lead_time.parquet
      inputs/
        sales/          (HiveDataset)
        prices/         (HiveDataset)
        economics/      (HiveDataset)
      artifacts/
        models/<partition_relpath>/   (standard OptiStock forecaster bundle)
      outputs/
        forecasts/      (HiveDataset)
        targets/        (HiveDataset)
        trajectories/   (HiveDataset)
        kpis/           (HiveDataset)
        _checkpoints/
          <stage>__<partition_slug>.done.json
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from opti_stock.models.base import BaseForecaster
from opti_stock.models.io import load_forecaster
from opti_stock.partitioned.hive import (
    HiveDataset,
    PartitionKey,
    normalize_partition_key,
    partition_key_to_dict,
    partition_key_to_relpath,
    partition_key_to_slug,
)
from opti_stock.partitioned.storage import StorageBackend, resolve_storage_backend


class PartitionedWorkspace:
    """
    High-level storage manager for a partitioned OptiStock run (local path or cloud URI).
    """

    def __init__(
        self,
        root_uri: str | Path,
        partition_cols: Sequence[str],
        backend: StorageBackend | None = None,
        compression: str = "snappy",
    ) -> None:
        self.backend = resolve_storage_backend(uri_or_path=root_uri, backend=backend)
        self.root_path = self.backend.normalize_path(root_uri)
        self.partition_cols: tuple[str, ...] = tuple(str(c) for c in partition_cols)
        self.compression = compression
        self.backend.makedirs(self.root_path)

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    @property
    def manifest_path(self) -> str:
        return self.backend.join(self.root_path, "manifest.json")

    def write_manifest(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": 1,
            "partition_cols": list(self.partition_cols),
            "backend_scheme": self.backend.scheme,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            payload.update(extra)
        self.backend.write_json(self.manifest_path, payload)
        return payload

    def read_manifest(self) -> dict[str, Any]:
        return self.backend.read_json(self.manifest_path)

    # ------------------------------------------------------------------
    # Small broadcast tables (calendar, lead_time, events, ...)
    # ------------------------------------------------------------------

    def broadcast_path(self, name: str) -> str:
        return self.backend.join(self.root_path, "broadcast", f"{name}.parquet")

    def has_broadcast(self, name: str) -> bool:
        return self.backend.exists(self.broadcast_path(name))

    def write_broadcast(self, name: str, df: pd.DataFrame) -> str:
        """Atomically write a small broadcast DataFrame (e.g., ``calendar``, ``lead_time``)."""
        table = pa.Table.from_pandas(df, preserve_index=False)
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression=self.compression)
        path = self.broadcast_path(name)
        self.backend.write_bytes(path, sink.getvalue().to_pybytes())
        return path

    def read_broadcast(self, name: str, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Read a small broadcast DataFrame by name."""
        path = self.broadcast_path(name)
        if not self.backend.exists(path):
            raise FileNotFoundError(f"Broadcast table {name!r} not found at {path!r}.")
        buf = pa.py_buffer(self.backend.read_bytes(path))
        table = pq.read_table(pa.BufferReader(buf), columns=list(columns) if columns else None)
        return table.to_pandas()

    def list_broadcasts(self) -> list[str]:
        bdir = self.backend.join(self.root_path, "broadcast")
        names: list[str] = []
        for child in self.backend.list_dir(bdir):
            base = child.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]
            if base.endswith(".parquet"):
                names.append(base[: -len(".parquet")])
        return sorted(names)

    # ------------------------------------------------------------------
    # Hive-partitioned input & output tables
    # ------------------------------------------------------------------

    def input_dataset(
        self,
        name: str,
        partition_cols: Sequence[str] | None = None,
    ) -> HiveDataset:
        cols = self.partition_cols if partition_cols is None else partition_cols
        return HiveDataset(
            root_uri=self.backend.join(self.root_path, "inputs", name),
            partition_cols=cols,
            backend=self.backend,
            compression=self.compression,
        )

    def output_dataset(
        self,
        name: str,
        partition_cols: Sequence[str] | None = None,
    ) -> HiveDataset:
        cols = self.partition_cols if partition_cols is None else partition_cols
        return HiveDataset(
            root_uri=self.backend.join(self.root_path, "outputs", name),
            partition_cols=cols,
            backend=self.backend,
            compression=self.compression,
        )

    def list_input_tables(self) -> list[str]:
        idir = self.backend.join(self.root_path, "inputs")
        return sorted(
            child.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]
            for child in self.backend.list_dir(idir)
        )

    # ------------------------------------------------------------------
    # Per-partition model artifacts (cloud-safe directory staging)
    # ------------------------------------------------------------------

    def model_dir(
        self,
        key: PartitionKey | Mapping[str, Any] | Any,
        model_name: str = "default",
    ) -> str:
        pkey = normalize_partition_key(key, self.partition_cols)
        rel = partition_key_to_relpath(pkey)
        return self.backend.join(self.root_path, "artifacts", "models", model_name, rel)

    def save_forecaster(
        self,
        key: PartitionKey | Mapping[str, Any] | Any,
        forecaster: BaseForecaster,
        model_name: str = "default",
    ) -> str:
        """Persist a fitted forecaster bundle for ``key`` via the backend's staging hook."""
        target = self.model_dir(key, model_name=model_name)
        if self.backend.exists(target):
            self.backend.remove_tree(target)
        with self.backend.stage_directory_for_write(target) as local_dir:
            forecaster.save(local_dir)
        return target

    def load_forecaster(
        self,
        key: PartitionKey | Mapping[str, Any] | Any,
        model_name: str = "default",
    ) -> BaseForecaster:
        """Load a fitted forecaster bundle for ``key`` via the backend's staging hook."""
        source = self.model_dir(key, model_name=model_name)
        with self.backend.stage_directory_for_read(source) as local_dir:
            return load_forecaster(local_dir)

    # ------------------------------------------------------------------
    # Idempotent per-partition checkpoints
    # ------------------------------------------------------------------

    def checkpoint_path(
        self,
        stage: str,
        key: PartitionKey | Mapping[str, Any] | Any,
    ) -> str:
        pkey = normalize_partition_key(key, self.partition_cols)
        slug = partition_key_to_slug(pkey)
        return self.backend.join(self.root_path, "outputs", "_checkpoints", f"{stage}__{slug}.done.json")

    def is_done(
        self,
        stage: str,
        key: PartitionKey | Mapping[str, Any] | Any,
    ) -> bool:
        return self.backend.exists(self.checkpoint_path(stage, key))

    def mark_done(
        self,
        stage: str,
        key: PartitionKey | Mapping[str, Any] | Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        pkey = normalize_partition_key(key, self.partition_cols)
        payload: dict[str, Any] = {
            "stage": stage,
            "partition": partition_key_to_dict(pkey),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "status": "done",
        }
        if metadata:
            payload.update(metadata)
        path = self.checkpoint_path(stage, key)
        self.backend.write_json(path, payload)
        return path

    def clear_checkpoints(self, stage: str | None = None) -> None:
        ckpt_dir = self.backend.join(self.root_path, "outputs", "_checkpoints")
        if not self.backend.exists(ckpt_dir):
            return
        if stage is None:
            self.backend.remove_tree(ckpt_dir)
            return
        prefix = f"{stage}__"
        for child in self.backend.list_dir(ckpt_dir):
            base = child.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]
            if base.startswith(prefix):
                self.backend.remove_tree(child)
