"""
Results computed from an opened AnnData file, shared by every session.

Entries are keyed by the file's key from :meth:`AnnDataSource.file_key`, its path
and a version, so a file that is opened again, replaced or rewritten gets new
entries rather than another file's; :func:`evict` drops a file's entries when
it is closed, as a session's temporary files are.
"""
from __future__ import annotations

import copy
import hashlib
import sys
import threading
import weakref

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

# A lock per opened file, by its key, held while reading genes not cached yet.
_READING_LOCKS: dict[tuple, threading.Lock] = {}
_READING_LOCKS_LOCK = threading.Lock()


def evict(path: str) -> None:
    """Drop every entry computed from the file at ``path``, in every version."""
    for cache in CACHES:
        cache.evict(lambda key: key[0][0] == path)
    with _READING_LOCKS_LOCK:
        for key in [key for key in _READING_LOCKS if key[0] == path]:
            del _READING_LOCKS[key]


def clear() -> None:
    for cache in CACHES:
        cache.clear()
    with _READING_LOCKS_LOCK:
        _READING_LOCKS.clear()


def resolve(adata: Any) -> tuple[tuple | None, Any, np.ndarray | None]:
    """
    Return ``(key, root, positions)``: the file key and opened AnnData that
    ``adata`` is or views, and the positions of its cells in it (None for all),
    or ``(None, adata, None)`` if it comes from no opened file.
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


# For each AnnData reading X from the file of an opened AnnData, by id (AnnData is not
# hashable), that opened AnnData, so its gene reads use the file's cached genes.
_X_ROOTS: dict[int, tuple[weakref.ref, weakref.ref]] = {}


def share_x(adata: Any, root: Any) -> None:
    """Record that ``adata`` reads X from the file of the opened AnnData ``root``, its cells matched by name."""
    key = id(adata)
    _X_ROOTS[key] = (weakref.ref(adata, lambda _: _X_ROOTS.pop(key, None)), weakref.ref(root))


def resolve_x(adata: Any) -> tuple[tuple | None, Any, np.ndarray | None]:
    """
    Like :func:`resolve`, but also for an AnnData sharing the X of an opened one
    through :func:`share_x`, or a view of it. Only for results of X alone.
    """
    from .source import AnnDataSource

    resolved = resolve(adata)
    if resolved[0] is not None:
        return resolved
    shared = getattr(adata, "_adata_ref", None) if adata.is_view else adata
    refs = _X_ROOTS.get(id(shared))
    root = None if refs is None or refs[0]() is not shared else refs[1]()
    key = None if root is None else AnnDataSource.file_key(root)
    if key is None or not root.obs_names.is_unique:
        return None, adata, None
    positions = root.obs_names.get_indexer(adata.obs_names)
    if (positions < 0).any():
        return None, adata, None
    return key, root, None if np.array_equal(positions, np.arange(root.n_obs)) else positions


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
    return gene_columns(adata, [index])[0]


def gene_columns(adata: Any, indices: list[int]) -> list[np.ndarray]:
    """
    Columns ``indices`` of ``adata.X`` as dense float arrays, read once per
    opened file and shared by every view of it. The ones not cached yet are
    read together, in a single pass over a backed matrix.
    """
    key, root, positions = resolve_x(adata)
    if key is None:
        return _read_columns(adata.X, list(indices))
    if root is not adata:
        if not root.var_names.is_unique:
            return _read_columns(adata.X, list(indices))
        indices = [root.var_names.get_loc(adata.var_names[index]) for index in indices]
    indices = [int(index) for index in indices]

    found = _cached_columns(key, indices)
    if len(found) < len(set(indices)):
        # Sessions missing genes of the same file read them one after another, so a
        # gene two sessions ask for at once is read by the first and found by the second.
        with _reading_lock(key):
            found.update(_cached_columns(key, set(indices) - set(found)))
            missing = sorted(set(indices) - set(found))
            for index, column in zip(missing, _read_columns(root.X, missing) if missing else []):
                column.setflags(write=False)
                GENE_COLUMNS.set((key, "gene", index), column)
                found[index] = column
    columns = [found[index] for index in indices]
    return columns if positions is None else [column[positions] for column in columns]


def _cached_columns(key: tuple, indices: Any) -> dict[int, np.ndarray]:
    found = {}
    for index in set(indices):
        column = GENE_COLUMNS.get((key, "gene", index), _MISSING)
        if column is not _MISSING:
            found[index] = column
    return found


def _reading_lock(key: tuple) -> threading.Lock:
    """The lock held while reading genes of the opened file ``key`` that are not cached yet."""
    with _READING_LOCKS_LOCK:
        return _READING_LOCKS.setdefault(key, threading.Lock())


def with_cached_genes(adata: Any) -> Any:
    """
    ``adata`` itself, or for a backed AnnData (or a view of one) an AnnData of
    the same cells, genes, metadata and embeddings whose X is a dask array
    that reads each gene through :func:`gene_columns`. Plotting code that reads
    genes from X, such as hv_anndata's ManifoldMap, then reads each gene once
    per file, instead of scanning the matrix on disk on every read. Without
    dask it returns ``adata``.
    """
    if not adata.isbacked:
        return adata
    try:
        import dask.array as da
    except ImportError:
        return adata
    import anndata as ad

    X = da.from_array(
        _GeneColumns(adata), chunks=(adata.n_obs, 1), asarray=False, fancy=False, meta=np.empty((0, 0)),
    )
    return ad.AnnData(
        X=X, obs=adata.obs, var=adata.var, obsm=dict(adata.obsm), uns=copy.deepcopy(dict(adata.uns)),
    )


class _GeneColumns:
    """The X of an AnnData as an array whose columns are read through :func:`gene_columns`."""

    ndim = 2
    dtype = np.dtype(float)

    def __init__(self, adata: Any):
        self.adata = adata
        self.shape = adata.shape

    def __getitem__(self, key: tuple) -> np.ndarray:
        rows, columns = key
        indices = np.atleast_1d(np.arange(self.shape[1])[columns]).tolist()
        if not indices:
            return np.zeros((self.shape[0], 0))[rows]
        return np.column_stack(gene_columns(self.adata, indices))[rows]


def _read_columns(matrix: Any, indices: list[int]) -> list[np.ndarray]:
    if not indices:
        return []
    if getattr(matrix, "format", None) == "csr" and getattr(matrix, "group", None) is not None:
        return _scan_csr_columns(matrix.group, indices)
    return [_dense_column(matrix, index) for index in indices]


# Stored entries of a backed CSR matrix read per step of a column scan, about 100 MB.
SCAN_ENTRIES = 2**23


def _scan_csr_columns(group: Any, indices: list[int]) -> list[np.ndarray]:
    """
    Columns ``indices`` of the CSR matrix stored in ``group`` (an HDF5 or
    zarr group), read in one pass over its stored entries, a step at a time.
    Slicing a column of a backed CSR matrix instead reads the whole matrix
    into memory, for every column.
    """
    wanted = np.unique(np.asarray(indices, dtype=np.int64))
    indptr = np.asarray(group["indptr"][...], dtype=np.int64)
    entries = int(indptr[-1])
    out = np.zeros((len(wanted), len(indptr) - 1))
    stored_columns, data = group["indices"], group["data"]
    for start in range(0, entries, SCAN_ENTRIES):
        stop = min(start + SCAN_ENTRIES, entries)
        columns = np.asarray(stored_columns[start:stop])
        hits = np.flatnonzero(np.isin(columns, wanted))
        if not len(hits):
            continue
        rows = np.searchsorted(indptr, hits + start, side="right") - 1
        values = np.asarray(data[start + hits[0]:start + hits[-1] + 1])[hits - hits[0]]
        out[np.searchsorted(wanted, columns[hits]), rows] = values
    # Copies, so a cached column does not keep the other columns read with it alive.
    return [out[np.searchsorted(wanted, index)].copy() for index in indices]


def _dense_column(matrix: Any, index: int) -> np.ndarray:
    from scipy.sparse import issparse

    values = matrix[:, index]
    values = values.toarray() if issparse(values) else np.asarray(values)
    return values.ravel().astype(float)
