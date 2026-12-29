"""
Hive-style partitioned Parquet dataset (`opti_stock.partitioned.hive`).

Supports:
- Writing an in-memory DataFrame into Hive-style Parquet partitions (``col=value/part-*.parquet``),
- Out-of-core **streaming** partitioning from large Parquet or CSV files without loading the
  full dataset into memory,
- Zero-data partition discovery (:meth:`HiveDataset.list_partitions`),
- Reading a **single partition** into memory with optional column projection
  (:meth:`HiveDataset.read_partition`), and
- Atomic single-partition writes (:meth:`HiveDataset.write_partition`).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from opti_stock.partitioned.storage import StorageBackend, resolve_storage_backend

# Canonical representation of a Hive partition key: ordered ((col, str_val), ...)
PartitionKey = tuple[tuple[str, str], ...]


def normalize_partition_key(
    key: PartitionKey | Mapping[str, Any] | Sequence[Any] | Any,
    partition_cols: Sequence[str],
) -> PartitionKey:
    """
    Normalize a user-provided partition identifier into a canonical :data:`PartitionKey`.

    Accepts:
    - A canonical tuple of ``(col, val)`` pairs: ``(("store_id", "CA_1"),)``
    - A dict/mapping: ``{"store_id": "CA_1"}``
    - A scalar (when ``len(partition_cols) == 1``): ``"CA_1"``
    - A positional sequence matching ``partition_cols``: ``("CA_1", "FOODS")``
    """
    cols = tuple(partition_cols)
    if not cols:
        return ()
    if isinstance(key, Mapping):
        missing = [c for c in cols if c not in key]
        if missing:
            raise KeyError(f"Partition key {dict(key)!r} is missing required columns {missing}.")
        return tuple((c, str(key[c])) for c in cols)
    if (
        isinstance(key, tuple)
        and len(key) == len(cols)
        and all(isinstance(item, tuple) and len(item) == 2 and item[0] == c for item, c in zip(key, cols))
    ):
        return tuple((c, str(v)) for c, v in key)
    if len(cols) == 1 and not isinstance(key, (list, tuple)):
        return ((cols[0], str(key)),)
    if isinstance(key, (list, tuple)) and len(key) == len(cols):
        return tuple((c, str(v)) for c, v in zip(cols, key))
    raise ValueError(
        f"Cannot normalize partition key {key!r} for partition_cols={cols!r}."
    )


def partition_key_to_dict(key: PartitionKey) -> dict[str, str]:
    """Convert a :data:`PartitionKey` to ``{col: value_str}``."""
    return {col: val for col, val in key}


def partition_key_to_relpath(key: PartitionKey) -> str:
    """Format a :data:`PartitionKey` as a Hive relative path (e.g. ``store_id=CA_1/cat_id=FOODS``)."""
    if not key:
        return ""
    return "/".join(f"{col}={quote(str(val), safe='-_ .')}" for col, val in key)


def partition_key_to_slug(key: PartitionKey) -> str:
    """Format a :data:`PartitionKey` as a flat, filesystem-safe identifier for checkpoint files."""
    if not key:
        return "__all__"
    return "__".join(f"{col}={quote(str(val), safe='-_.')}" for col, val in key)


def _write_table_to_backend(
    table: pa.Table,
    target_path: str,
    backend: StorageBackend,
    compression: str = "snappy",
) -> None:
    """Serialize a PyArrow Table to Parquet bytes and write atomically via ``backend``."""
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression=compression)
    backend.write_bytes(target_path, sink.getvalue().to_pybytes())


def _split_dataframe_by_partition(
    df: pd.DataFrame,
    partition_cols: tuple[str, ...],
) -> list[tuple[PartitionKey, pd.DataFrame]]:
    """Group ``df`` by ``partition_cols`` without losing columns or empty partitions."""
    if not partition_cols:
        return [((), df)]
    missing = [c for c in partition_cols if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing partition column(s): {missing}.")
    if df.empty:
        return []
    grouped = df.groupby(list(partition_cols), observed=True, sort=True)
    out: list[tuple[PartitionKey, pd.DataFrame]] = []
    for raw_key, sub_df in grouped:
        vals = raw_key if isinstance(raw_key, tuple) else (raw_key,)
        pkey = tuple((c, str(v)) for c, v in zip(partition_cols, vals))
        out.append((pkey, sub_df))
    return out


class HiveDataset:
    """
    Hive-style partitioned Parquet dataset backed by any :class:`StorageBackend`.

    Directory layout
    ----------------
    ::

        <root_uri>/
          store_id=CA_1/
            part-00000.parquet
          store_id=TX_1/
            part-00000.parquet

    Partition columns are encoded in the Hive directory hierarchy and omitted from the
    inner Parquet files (standard Hive convention), then restored automatically when
    calling :meth:`read_partition` or :meth:`read_all`.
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

    def partition_dir(self, key: PartitionKey | Mapping[str, Any] | Any) -> str:
        """Return the backend path to the directory holding ``key``."""
        pkey = normalize_partition_key(key, self.partition_cols)
        rel = partition_key_to_relpath(pkey)
        return self.backend.join(self.root_path, rel) if rel else self.root_path

    def exists(self) -> bool:
        """Return ``True`` if the dataset root directory exists."""
        return self.backend.exists(self.root_path)

    def write_partition(
        self,
        key: PartitionKey | Mapping[str, Any] | Any,
        df: pd.DataFrame,
        filename: str = "part-00000.parquet",
        overwrite_partition: bool = True,
    ) -> str:
        """
        Write a single partition's DataFrame atomically to its Hive directory.

        Partition columns present in ``df`` are stripped before writing (standard Hive
        convention) and reconstructed automatically on read.
        """
        pkey = normalize_partition_key(key, self.partition_cols)
        part_dir = self.partition_dir(pkey)
        if overwrite_partition and self.backend.exists(part_dir):
            self.backend.remove_tree(part_dir)
        self.backend.makedirs(part_dir)

        drop_cols = [c for c in self.partition_cols if c in df.columns]
        payload = df.drop(columns=drop_cols) if drop_cols else df.copy(deep=False)
        if payload.attrs:
            payload = payload.copy(deep=False)
            payload.attrs = {}
        table = pa.Table.from_pandas(payload, preserve_index=False)
        out_path = self.backend.join(part_dir, filename)
        _write_table_to_backend(table, out_path, self.backend, compression=self.compression)
        return out_path

    def write_dataframe(
        self,
        df: pd.DataFrame,
        mode: str = "overwrite",
    ) -> list[PartitionKey]:
        """
        Partition an in-memory DataFrame into Hive-style Parquet files.

        Parameters
        ----------
        df : pd.DataFrame
            Input table containing all ``self.partition_cols``.
        mode : {"overwrite", "append"}
            ``"overwrite"`` clears existing dataset contents first; ``"append"`` writes
            new part files alongside existing partitions.
        """
        if mode not in ("overwrite", "append"):
            raise ValueError(f"mode must be 'overwrite' or 'append', got {mode!r}.")
        if mode == "overwrite" and self.backend.exists(self.root_path):
            self.backend.remove_tree(self.root_path)
        self.backend.makedirs(self.root_path)

        written: list[PartitionKey] = []
        for pkey, sub_df in _split_dataframe_by_partition(df, self.partition_cols):
            if mode == "overwrite":
                self.write_partition(pkey, sub_df, filename="part-00000.parquet", overwrite_partition=True)
            else:
                part_dir = self.partition_dir(pkey)
                existing = [p for p in self.backend.list_dir(part_dir) if p.endswith(".parquet")]
                fname = f"part-{len(existing):05d}.parquet"
                self.write_partition(pkey, sub_df, filename=fname, overwrite_partition=False)
            written.append(pkey)
        return written

    def partition_from_parquet(
        self,
        source_paths: str | Path | Sequence[str | Path],
        batch_size: int = 250_000,
        columns: Sequence[str] | None = None,
        mode: str = "overwrite",
    ) -> list[PartitionKey]:
        """
        Stream one or more large Parquet files into Hive partitions **out-of-core**
        using PyArrow's RecordBatch scanner (peak RAM bounded by ``batch_size`` rows).
        """
        if mode not in ("overwrite", "append"):
            raise ValueError(f"mode must be 'overwrite' or 'append', got {mode!r}.")
        if mode == "overwrite" and self.backend.exists(self.root_path):
            self.backend.remove_tree(self.root_path)
        self.backend.makedirs(self.root_path)

        paths = [source_paths] if isinstance(source_paths, (str, Path)) else list(source_paths)
        norm_paths = [str(Path(p).resolve()) for p in paths]
        src_ds = ds.dataset(norm_paths, format="parquet")

        scan_cols = list(columns) if columns is not None else None
        if scan_cols is not None:
            for c in self.partition_cols:
                if c not in scan_cols:
                    scan_cols.append(c)

        scanner = src_ds.scanner(columns=scan_cols, batch_size=batch_size)
        part_counters: dict[PartitionKey, int] = {}
        for batch in scanner.to_batches():
            chunk_df = batch.to_pandas()
            for pkey, sub_df in _split_dataframe_by_partition(chunk_df, self.partition_cols):
                idx = part_counters.get(pkey, 0)
                if mode == "append" and idx == 0:
                    existing = [
                        p for p in self.backend.list_dir(self.partition_dir(pkey)) if p.endswith(".parquet")
                    ]
                    idx = len(existing)
                fname = f"part-{idx:05d}.parquet"
                self.write_partition(pkey, sub_df, filename=fname, overwrite_partition=False)
                part_counters[pkey] = idx + 1
        return sorted(part_counters.keys())

    def partition_from_csv(
        self,
        source_paths: str | Path | Sequence[str | Path],
        chunksize: int = 250_000,
        mode: str = "overwrite",
        read_csv_kwargs: Mapping[str, Any] | None = None,
    ) -> list[PartitionKey]:
        """
        Stream one or more large CSV files into Hive partitions **out-of-core**
        using ``pandas.read_csv(..., chunksize=chunksize)``.
        """
        if mode not in ("overwrite", "append"):
            raise ValueError(f"mode must be 'overwrite' or 'append', got {mode!r}.")
        if mode == "overwrite" and self.backend.exists(self.root_path):
            self.backend.remove_tree(self.root_path)
        self.backend.makedirs(self.root_path)

        paths = [source_paths] if isinstance(source_paths, (str, Path)) else list(source_paths)
        kwargs = dict(read_csv_kwargs or {})
        part_counters: dict[PartitionKey, int] = {}
        for path in paths:
            for chunk_df in pd.read_csv(path, chunksize=chunksize, **kwargs):
                for pkey, sub_df in _split_dataframe_by_partition(chunk_df, self.partition_cols):
                    idx = part_counters.get(pkey, 0)
                    if mode == "append" and idx == 0:
                        existing = [
                            p for p in self.backend.list_dir(self.partition_dir(pkey)) if p.endswith(".parquet")
                        ]
                        idx = len(existing)
                    fname = f"part-{idx:05d}.parquet"
                    self.write_partition(pkey, sub_df, filename=fname, overwrite_partition=False)
                    part_counters[pkey] = idx + 1
        return sorted(part_counters.keys())

    def list_partitions(self) -> list[PartitionKey]:
        """
        Discover all Hive partition keys under ``root_path`` using directory metadata only
        (no Parquet files are read).
        """
        if not self.exists():
            return []
        if not self.partition_cols:
            fs = self.backend.pyarrow_fs()
            infos = fs.get_file_info(pafs.FileSelector(self.root_path, recursive=False))
            has_parquet = any(i.type == pafs.FileType.File and i.path.endswith(".parquet") for i in infos)
            return [()] if has_parquet else []

        results: list[PartitionKey] = []

        def _walk(curr_path: str, depth: int, prefix: list[tuple[str, str]]) -> None:
            expected_col = self.partition_cols[depth]
            expected_prefix = f"{expected_col}="
            for child in self.backend.list_dir(curr_path):
                name = child.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]
                if not name.startswith(expected_prefix):
                    continue
                val = unquote(name[len(expected_prefix) :])
                next_prefix = [*prefix, (expected_col, val)]
                if depth + 1 == len(self.partition_cols):
                    # Verify at least one parquet file exists in this leaf partition
                    leaf_children = self.backend.list_dir(child)
                    if any(c.endswith(".parquet") for c in leaf_children):
                        results.append(tuple(next_prefix))
                else:
                    _walk(child, depth + 1, next_prefix)

        _walk(self.root_path, 0, [])
        return sorted(results)

    def read_partition(
        self,
        key: PartitionKey | Mapping[str, Any] | Any,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """
        Read **only** the Parquet files belonging to ``key`` into memory.

        Parameters
        ----------
        key : PartitionKey | Mapping | Any
            Target partition identifier.
        columns : sequence of str, optional
            Column projection; if provided, only these columns are read from disk
            (partition columns requested here are attached automatically).
        """
        pkey = normalize_partition_key(key, self.partition_cols)
        part_dir = self.partition_dir(pkey)
        if not self.backend.exists(part_dir):
            raise FileNotFoundError(f"Partition {pkey!r} not found at {part_dir!r}.")

        fs = self.backend.pyarrow_fs()
        # Filter out partition columns from the inner Parquet projection since Hive omits them
        req_cols = list(columns) if columns is not None else None
        inner_cols: list[str] | None = None
        if req_cols is not None:
            inner_cols = [c for c in req_cols if c not in self.partition_cols]

        sub_ds = ds.dataset(part_dir, filesystem=fs, format="parquet")
        if inner_cols is not None:
            available = set(sub_ds.schema.names)
            inner_cols = [c for c in inner_cols if c in available]
        table = sub_ds.to_table(columns=inner_cols)
        df = table.to_pandas()

        # Re-attach partition columns in canonical order
        for col, val in pkey:
            if req_cols is None or col in req_cols:
                if col not in df.columns:
                    df[col] = val

        if req_cols is not None:
            ordered = [c for c in req_cols if c in df.columns]
            df = df[ordered]
        return df

    def read_all(
        self,
        columns: Sequence[str] | None = None,
        partitions: Iterable[PartitionKey | Mapping[str, Any] | Any] | None = None,
    ) -> pd.DataFrame:
        """Read and concatenate all (or selected) partitions. Best reserved for small summary tables."""
        keys = (
            [normalize_partition_key(k, self.partition_cols) for k in partitions]
            if partitions is not None
            else self.list_partitions()
        )
        if not keys:
            return pd.DataFrame()
        frames = [self.read_partition(k, columns=columns) for k in keys]
        return pd.concat(frames, ignore_index=True)
