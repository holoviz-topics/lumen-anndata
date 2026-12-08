"""
Results computed from an opened AnnData file, shared by every session.

Entries are keyed by the file's key from :meth:`AnnDataSource.file_key`, its path
and a version, so a file that is opened again, replaced or rewritten gets new
entries rather than another file's; :func:`evict` drops a file's entries when
it is closed, as a session's temporary files are.
"""
from __future__ import annotations

import hashlib
import sys
import threading

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import numpy as np


class LRUCache:
    """A thread-safe least-recently-used cache bounded in entries and bytes."""

    def __init__(self, max_items: int, max_bytes: int):
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._entries: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    @property
    def nbytes(self) -> int:
        return self._bytes

    def get(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            if key not in self._entries:
                return default
            self._entries.move_to_end(key)
            return self._entries[key][0]

    def set(self, key: Hashable, value: Any) -> None:
        size = _nbytes(value)
        with self._lock:
            if key in self._entries:
                self._bytes -= self._entries.pop(key)[1]
            if size > self.max_bytes:
                return
            self._entries[key] = (value, size)
            self._bytes += size
            while len(self._entries) > self.max_items or self._bytes > self.max_bytes:
                self._bytes -= self._entries.popitem(last=False)[1][1]

    def get_or_compute(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            value = compute()
            self.set(key, value)
        return value

    def evict(self, predicate: Callable[[Hashable], bool]) -> None:
        with self._lock:
            for key in [k for k in self._entries if predicate(k)]:
                self._bytes -= self._entries.pop(key)[1]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0


_MISSING = object()


def _nbytes(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    return sys.getsizeof(value)


# One gene of an 83k-cell atlas is 0.66 MB, so this holds a few hundred genes.
GENE_COLUMNS = LRUCache(max_items=1024, max_bytes=256 * 2**20)

# Rendered PNGs of static embedding figures, a few hundred kB each.
FIGURES = LRUCache(max_items=256, max_bytes=128 * 2**20)

CACHES = (GENE_COLUMNS, FIGURES)


def evict(path: str) -> None:
    """Drop every entry computed from the file at ``path``, in every version."""
    for cache in CACHES:
        cache.evict(lambda key: key[0][0] == path)


def clear() -> None:
    for cache in CACHES:
        cache.clear()


def resolve(adata: Any) -> tuple[tuple | None, Any, np.ndarray | None]:
    """
    The file key of the opened AnnData ``adata`` is, or is a view of; that
    opened AnnData; and the positions of ``adata``'s cells in it, None when
    ``adata`` is the opened AnnData itself. The key is None when ``adata`` is
    not an opened file or a view of one.
    """
    from .source import AnnDataSource

    key = AnnDataSource.file_key(adata)
    if key is not None:
        return key, adata, None
    root = getattr(adata, "_adata_ref", None) if adata.is_view else None
    key = None if root is None else AnnDataSource.file_key(root)
    if key is None or not root.obs_names.is_unique:
        return None, adata, None
    positions = root.obs_names.get_indexer(adata.obs_names)
    if (positions < 0).any():
        return None, adata, None
    return key, root, positions


def cells_key(positions: np.ndarray | None) -> Hashable:
    """A short key for the cells at ``positions`` of an opened AnnData, or all of them for None."""
    if positions is None:
        return "all"
    digest = hashlib.blake2b(np.ascontiguousarray(positions, dtype=np.int64).tobytes(), digest_size=16)
    return (len(positions), digest.hexdigest())


def gene_column(adata: Any, index: int) -> np.ndarray:
    """
    Column ``index`` of ``adata.X`` as a dense float array, read once per
    opened file and shared by every view of it.
    """
    key, root, positions = resolve(adata)
    if key is None:
        return _dense_column(adata.X, index)
    if root is not adata:
        if not root.var_names.is_unique:
            return _dense_column(adata.X, index)
        index = root.var_names.get_loc(adata.var_names[index])

    def read():
        column = _dense_column(root.X, index)
        column.setflags(write=False)
        return column

    column = GENE_COLUMNS.get_or_compute((key, "gene", int(index)), read)
    return column if positions is None else column[positions]


def _dense_column(matrix: Any, index: int) -> np.ndarray:
    from scipy.sparse import issparse

    values = matrix[:, index]
    values = values.toarray() if issparse(values) else np.asarray(values)
    return values.ravel().astype(float)
