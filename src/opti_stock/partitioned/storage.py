"""
Generalizable storage backend abstraction (`opti_stock.partitioned.storage`).

Provides a minimal, URI-addressed filesystem contract backed by ``pyarrow.fs`` so that
:class:`~opti_stock.partitioned.hive.HiveDataset` and
:class:`~opti_stock.partitioned.workspace.PartitionedWorkspace` run identically on local
disk today and on cloud object stores (e.g., Google Cloud Storage via ``gs://``) once a
cloud backend is registered with :func:`register_storage_backend`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

import pyarrow.fs as pafs


class StorageBackend(ABC):
    """
    Abstract storage backend for partitioned Parquet datasets, JSON checkpoints,
    and directory-based model bundles.

    To add Google Cloud Storage (``gs://``) support later, subclass :class:`StorageBackend`,
    implement the abstract methods using ``pyarrow.fs.GcsFileSystem`` (or ``gcsfs`` wrapped
    in ``pyarrow.fs.PyFileSystem(pafs.FSSpecHandler(...))``), and register it via
    ``register_storage_backend("gs", GCSStorageBackend)``.
    """

    scheme: str = "file"

    @abstractmethod
    def pyarrow_fs(self) -> pafs.FileSystem:
        """Return the ``pyarrow.fs.FileSystem`` used by PyArrow Dataset/Parquet I/O."""

    @abstractmethod
    def normalize_path(self, uri_or_path: str | Path) -> str:
        """Convert a user URI or path into the normalized path expected by :meth:`pyarrow_fs`."""

    def join(self, base: str, *parts: str) -> str:
        """Join path segments cleanly for this backend."""
        cleaned = [str(base).rstrip("/\\")]
        for part in parts:
            p = str(part).strip("/\\")
            if p:
                cleaned.append(p)
        return "/".join(cleaned)

    @abstractmethod
    def exists(self, path: str) -> bool:
        """Return ``True`` if a file or directory exists at ``path``."""

    @abstractmethod
    def makedirs(self, path: str) -> None:
        """Ensure directory ``path`` exists (no-op for prefix-only object stores)."""

    @abstractmethod
    def list_dir(self, path: str) -> list[str]:
        """Return immediate child paths under ``path`` (empty list if ``path`` does not exist)."""

    @abstractmethod
    def read_bytes(self, path: str) -> bytes:
        """Read full raw bytes of the object/file at ``path``."""

    @abstractmethod
    def write_bytes(self, path: str, data: bytes) -> None:
        """Atomically write raw bytes to ``path`` (creating parent directories if needed)."""

    @abstractmethod
    def remove_tree(self, path: str) -> None:
        """Recursively delete ``path`` if it exists."""

    def read_json(self, path: str) -> dict[str, Any]:
        """Read and parse a UTF-8 JSON object from ``path``."""
        return json.loads(self.read_bytes(path).decode("utf-8"))

    def write_json(self, path: str, payload: dict[str, Any]) -> None:
        """Serialize ``payload`` as pretty UTF-8 JSON and write atomically to ``path``."""
        raw = json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8")
        self.write_bytes(path, raw)

    @contextmanager
    def stage_directory_for_write(self, target_dir: str) -> Iterator[Path]:
        """
        Yield a local :class:`pathlib.Path` for writing directory-based artifacts
        (such as OptiStock forecaster bundles). On remote backends, contents are
        synced to ``target_dir`` when the context exits cleanly.
        """
        with tempfile.TemporaryDirectory(prefix="optistock_stage_out_") as tmp:
            local_dir = Path(tmp) / "bundle"
            local_dir.mkdir(parents=True, exist_ok=True)
            yield local_dir
            self._upload_directory(local_dir, target_dir)

    @contextmanager
    def stage_directory_for_read(self, source_dir: str) -> Iterator[Path]:
        """
        Yield a local :class:`pathlib.Path` containing the contents of ``source_dir``
        for loading directory-based artifacts (such as OptiStock forecaster bundles).
        """
        with tempfile.TemporaryDirectory(prefix="optistock_stage_in_") as tmp:
            local_dir = Path(tmp) / "bundle"
            local_dir.mkdir(parents=True, exist_ok=True)
            self._download_directory(source_dir, local_dir)
            yield local_dir

    def _upload_directory(self, local_dir: Path, target_dir: str) -> None:
        """Default recursive upload using :meth:`write_bytes` (overridable by cloud backends)."""
        for item in local_dir.rglob("*"):
            if item.is_file():
                rel = item.relative_to(local_dir).as_posix()
                self.write_bytes(self.join(target_dir, rel), item.read_bytes())

    def _download_directory(self, source_dir: str, local_dir: Path) -> None:
        """Default recursive download using :meth:`pyarrow_fs` (overridable by cloud backends)."""
        fs = self.pyarrow_fs()
        norm_src = self.normalize_path(source_dir).rstrip("/")
        infos = fs.get_file_info(pafs.FileSelector(norm_src, recursive=True))
        for info in infos:
            if info.type == pafs.FileType.File:
                rel = info.path[len(norm_src) :].lstrip("/")
                dest = local_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(self.read_bytes(info.path))


class LocalStorageBackend(StorageBackend):
    """
    Local-disk :class:`StorageBackend` powered by ``pyarrow.fs.LocalFileSystem``.

    - Uses atomic write-then-rename (``os.replace``) for files and checkpoints so partial
      writes are never visible after crashes.
    - Overrides :meth:`stage_directory_for_write` and :meth:`stage_directory_for_read` to
      operate **zero-copy** directly on the target local directory.
    """

    scheme: str = "file"

    def __init__(self) -> None:
        self._fs = pafs.LocalFileSystem()

    def pyarrow_fs(self) -> pafs.FileSystem:
        return self._fs

    def normalize_path(self, uri_or_path: str | Path) -> str:
        raw = str(uri_or_path)
        if raw.startswith("file://"):
            parsed = urlparse(raw)
            # Handle file:///C:/... on Windows and file:///path on POSIX
            p = parsed.path
            if os.name == "nt" and len(p) >= 3 and p[0] == "/" and p[2] == ":":
                p = p[1:]
            return str(Path(p).resolve())
        return str(Path(raw).resolve())

    def join(self, base: str, *parts: str) -> str:
        return str(Path(base).joinpath(*parts))

    def exists(self, path: str) -> bool:
        return Path(self.normalize_path(path)).exists()

    def makedirs(self, path: str) -> None:
        Path(self.normalize_path(path)).mkdir(parents=True, exist_ok=True)

    def list_dir(self, path: str) -> list[str]:
        p = Path(self.normalize_path(path))
        if not p.exists() or not p.is_dir():
            return []
        return sorted(str(child) for child in p.iterdir())

    def read_bytes(self, path: str) -> bytes:
        return Path(self.normalize_path(path)).read_bytes()

    def write_bytes(self, path: str, data: bytes) -> None:
        target = Path(self.normalize_path(path))
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def remove_tree(self, path: str) -> None:
        target = Path(self.normalize_path(path))
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()

    @contextmanager
    def stage_directory_for_write(self, target_dir: str) -> Iterator[Path]:
        target = Path(self.normalize_path(target_dir))
        target.mkdir(parents=True, exist_ok=True)
        yield target

    @contextmanager
    def stage_directory_for_read(self, source_dir: str) -> Iterator[Path]:
        source = Path(self.normalize_path(source_dir))
        if not source.exists():
            raise FileNotFoundError(f"Artifact directory does not exist: {source}")
        yield source


# Registry mapping URI scheme -> StorageBackend factory
_BACKEND_REGISTRY: dict[str, Callable[[], StorageBackend]] = {
    "": LocalStorageBackend,
    "file": LocalStorageBackend,
}


def register_storage_backend(
    scheme: str,
    factory: Callable[[], StorageBackend],
) -> None:
    """
    Register a :class:`StorageBackend` factory for a URI scheme (e.g., ``"gs"``).

    Example
    -------
    >>> register_storage_backend("gs", GCSStorageBackend)
    """
    key = scheme.strip().lower().rstrip(":/")
    if not key:
        raise ValueError("Storage backend scheme must be non-empty (e.g., 'gs', 's3').")
    _BACKEND_REGISTRY[key] = factory


def registered_storage_backends() -> tuple[str, ...]:
    """Return all registered non-empty URI schemes."""
    return tuple(sorted(k for k in _BACKEND_REGISTRY if k))


def _extract_uri_scheme(uri_or_path: str | Path) -> str:
    raw = str(uri_or_path).strip()
    if "://" not in raw:
        return ""
    scheme = raw.split("://", 1)[0].lower()
    # Guard against Windows drive letters like "C:\"
    if len(scheme) == 1:
        return ""
    return scheme


def resolve_storage_backend(
    uri_or_path: str | Path,
    backend: StorageBackend | None = None,
) -> StorageBackend:
    """Resolve the :class:`StorageBackend` for ``uri_or_path``."""
    if backend is not None:
        return backend
    scheme = _extract_uri_scheme(uri_or_path)
    factory = _BACKEND_REGISTRY.get(scheme)
    if factory is None:
        raise NotImplementedError(
            f"No StorageBackend registered for URI scheme {scheme!r} (from {uri_or_path!r}). "
            f"Registered schemes: {registered_storage_backends()}. "
            f"To enable cloud storage (e.g., GCS), implement a StorageBackend subclass and call "
            f"register_storage_backend({scheme!r}, YourBackendClass)."
        )
    return factory()
