"""Storage for vectors, their IDs and their metadata.

`VectorStore` is the layer every index is built on. It keeps:

* all vectors in a single float32 matrix (one row per vector),
* a two-way mapping between user IDs ("doc-42") and row numbers (0, 1, 2, ...),
* an optional metadata dict per vector,
* a "deleted" flag per row.

Design decisions
----------------
Contiguous matrix
    Keeping every vector in one NumPy array lets the metrics compare a query
    against all of them with a single matrix multiply.

Capacity doubling
    The matrix is allocated with spare rows. When it fills up, its capacity
    doubles. Copying happens only O(log N) times, so adding a vector costs
    O(D) on average (amortised), instead of O(N * D) for growing by one row.

Tombstone deletes
    Deleting a vector only sets a flag; the row stays where it is. Indexes
    refer to vectors by row number, and removing a row would shift every row
    after it and break those references. Searches skip flagged rows.
    `compact()` reclaims the space later, and returns how rows moved so an
    index can be rebuilt.

Cached squared norms
    |x|^2 is computed once on insert, so Euclidean search can use the fast
    expansion in `metrics.squared_euclidean_batch` without recomputing it.
"""

from __future__ import annotations

from typing import Any, Hashable, Iterable, Sequence

import numpy as np

VectorId = Hashable  # usually str or int

_INITIAL_CAPACITY = 1024


class VectorStore:
    """An append-only matrix of vectors with IDs, metadata and soft deletes."""

    def __init__(self, dim: int, initial_capacity: int = _INITIAL_CAPACITY):
        if not isinstance(dim, (int, np.integer)) or dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        self.dim = int(dim)
        capacity = max(1, int(initial_capacity))

        self._vectors = np.zeros((capacity, self.dim), dtype=np.float32)
        self._sq_norms = np.zeros(capacity, dtype=np.float32)
        self._deleted = np.zeros(capacity, dtype=bool)
        self._row_ids: list[VectorId] = []          # row -> id
        self._metadata: list[dict[str, Any] | None] = []
        self._id_to_row: dict[VectorId, int] = {}   # id -> row (live vectors only)
        self._size = 0                               # rows used, deleted included

    # ------------------------------------------------------------------
    # Sizes
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of live (not deleted) vectors."""
        return len(self._id_to_row)

    def __contains__(self, vector_id: VectorId) -> bool:
        return vector_id in self._id_to_row

    @property
    def size(self) -> int:
        """Number of rows in use, deleted rows included."""
        return self._size

    @property
    def capacity(self) -> int:
        return self._vectors.shape[0]

    @property
    def num_deleted(self) -> int:
        return self._size - len(self)

    # ------------------------------------------------------------------
    # Read-only views used by the indexes
    # ------------------------------------------------------------------

    @property
    def vectors(self) -> np.ndarray:
        """All used rows, shape (size, dim). Deleted rows are included; use `live_mask`."""
        view = self._vectors[: self._size]
        view.flags.writeable = False
        return view

    @property
    def sq_norms(self) -> np.ndarray:
        """Cached |x|^2 for every used row, shape (size,)."""
        view = self._sq_norms[: self._size]
        view.flags.writeable = False
        return view

    @property
    def live_mask(self) -> np.ndarray:
        """Boolean array, True where the row holds a live vector."""
        return ~self._deleted[: self._size]

    def live_rows(self) -> np.ndarray:
        """Row numbers of all live vectors."""
        return np.flatnonzero(self.live_mask)

    def is_deleted(self, row: int) -> bool:
        return bool(self._deleted[row])

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _check_vectors(self, vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("vectors must not contain NaN or infinity")
        return arr

    def _check_new_ids(self, ids: Sequence[VectorId]) -> None:
        seen: set[VectorId] = set()
        for vid in ids:
            if vid is None:
                raise ValueError("vector IDs must not be None")
            if vid in self._id_to_row:
                raise KeyError(f"ID {vid!r} already exists")
            if vid in seen:
                raise KeyError(f"ID {vid!r} appears twice in the same batch")
            seen.add(vid)

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new_cap = self.capacity
        while new_cap < needed:
            new_cap *= 2
        self._vectors = _grow(self._vectors, new_cap)
        self._sq_norms = _grow(self._sq_norms, new_cap)
        self._deleted = _grow(self._deleted, new_cap)

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------

    def add(self, vector_id: VectorId, vector: Sequence[float],
            metadata: dict[str, Any] | None = None) -> int:
        """Add one vector and return its row number."""
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"expected a 1-D vector, got shape {arr.shape}")
        return int(self.add_batch([vector_id], arr[None, :], [metadata])[0])

    def add_batch(self, ids: Sequence[VectorId], vectors: np.ndarray,
                  metadata: Iterable[dict[str, Any] | None] | None = None) -> np.ndarray:
        """Add many vectors at once and return their row numbers.

        Everything is validated before anything is written, so a bad batch
        leaves the store unchanged.
        """
        ids = list(ids)
        arr = self._check_vectors(vectors)
        if len(ids) != arr.shape[0]:
            raise ValueError(f"got {len(ids)} IDs for {arr.shape[0]} vectors")
        metas = [None] * len(ids) if metadata is None else list(metadata)
        if len(metas) != len(ids):
            raise ValueError(f"got {len(metas)} metadata entries for {len(ids)} vectors")
        for meta in metas:
            if meta is not None and not isinstance(meta, dict):
                raise TypeError("metadata must be a dict or None")
        self._check_new_ids(ids)

        n = len(ids)
        start, end = self._size, self._size + n
        self._ensure_capacity(end)

        self._vectors[start:end] = arr
        self._sq_norms[start:end] = np.einsum("ij,ij->i", arr, arr)
        self._deleted[start:end] = False
        for offset, (vid, meta) in enumerate(zip(ids, metas)):
            self._id_to_row[vid] = start + offset
            self._row_ids.append(vid)
            self._metadata.append(dict(meta) if meta else None)
        self._size = end
        return np.arange(start, end)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def row_of(self, vector_id: VectorId) -> int:
        """Row number of a live vector. Raises KeyError if missing or deleted."""
        try:
            return self._id_to_row[vector_id]
        except KeyError:
            raise KeyError(f"no vector with ID {vector_id!r}") from None

    def id_of(self, row: int) -> VectorId:
        """User ID stored in a row (also works for deleted rows)."""
        if not 0 <= row < self._size:
            raise IndexError(f"row {row} out of range")
        return self._row_ids[row]

    def ids_of(self, rows: Iterable[int]) -> list[VectorId]:
        return [self._row_ids[r] for r in rows]

    def get(self, vector_id: VectorId) -> np.ndarray:
        """Copy of a stored vector."""
        return self._vectors[self.row_of(vector_id)].copy()

    def get_metadata(self, vector_id: VectorId) -> dict[str, Any] | None:
        meta = self._metadata[self.row_of(vector_id)]
        return dict(meta) if meta else None

    def metadata_of_row(self, row: int) -> dict[str, Any] | None:
        return self._metadata[row]

    def ids(self) -> list[VectorId]:
        """IDs of all live vectors, in insertion order."""
        return [self._row_ids[r] for r in self.live_rows()]

    # ------------------------------------------------------------------
    # Delete and compact
    # ------------------------------------------------------------------

    def delete(self, vector_id: VectorId) -> int:
        """Mark a vector as deleted and return its row. The ID can be reused."""
        row = self.row_of(vector_id)
        self._deleted[row] = True
        del self._id_to_row[vector_id]
        return row

    def compact(self) -> np.ndarray:
        """Remove deleted rows to free space.

        Returns `old_to_new`, an array of length `size` (before compaction)
        where old_to_new[old_row] is the new row, or -1 if the row was
        deleted. Indexes that store row numbers must be rebuilt afterwards.
        """
        old_size = self._size
        keep = self.live_rows()
        old_to_new = np.full(old_size, -1, dtype=np.int64)
        old_to_new[keep] = np.arange(len(keep))

        n = len(keep)
        self._vectors[:n] = self._vectors[keep]
        self._sq_norms[:n] = self._sq_norms[keep]
        self._deleted[:old_size] = False
        self._row_ids = [self._row_ids[r] for r in keep]
        self._metadata = [self._metadata[r] for r in keep]
        self._id_to_row = {vid: i for i, vid in enumerate(self._row_ids)}
        self._size = n
        return old_to_new

    # ------------------------------------------------------------------
    # Memory usage (for the benchmarks)
    # ------------------------------------------------------------------

    def memory_bytes(self) -> int:
        """Approximate bytes used by the NumPy arrays (allocated capacity).

        Python-level overhead for IDs and metadata is not included.
        """
        return self._vectors.nbytes + self._sq_norms.nbytes + self._deleted.nbytes

    def __repr__(self) -> str:
        return (f"VectorStore(dim={self.dim}, live={len(self)}, "
                f"deleted={self.num_deleted}, capacity={self.capacity})")


def _grow(arr: np.ndarray, new_rows: int) -> np.ndarray:
    """Return a copy of `arr` with `new_rows` rows; the extra rows are zeros."""
    out = np.zeros((new_rows,) + arr.shape[1:], dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out
