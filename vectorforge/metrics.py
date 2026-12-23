"""Similarity and distance metrics, implemented from scratch.

There are three metrics:

* dot product          a . b                     higher = more similar
* cosine similarity    (a . b) / (|a| |b|)       higher = more similar, in [-1, 1]
* Euclidean distance   sqrt(sum (a_i - b_i)^2)   lower  = more similar

Each metric comes in two forms:

1. A *reference* version written with plain Python loops (`*_ref`). It mirrors
   the textbook formula and is used in the tests as ground truth.
2. A *vectorised* NumPy version that compares a query against many vectors at
   once. The indexes use these, because they are much faster.

Indexes never call the distance functions directly. They call `scores()`, which
turns every metric into a "higher is better" score (Euclidean distance is
negated). Top-K search can then simply take the K largest scores, whichever
metric is in use.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

METRICS = ("cosine", "euclidean", "dot")

# Norms smaller than this are treated as zero, to avoid dividing by ~0.
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Reference implementations (pure Python, one pair of vectors)
# ---------------------------------------------------------------------------

def _check_same_length(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise ValueError(f"vectors have different lengths: {len(a)} and {len(b)}")


def dot_ref(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product: sum of element-wise products."""
    _check_same_length(a, b)
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def norm_ref(a: Sequence[float]) -> float:
    """Euclidean length (L2 norm) of a vector."""
    return math.sqrt(dot_ref(a, a))


def euclidean_ref(a: Sequence[float], b: Sequence[float]) -> float:
    """Straight-line distance between two points."""
    _check_same_length(a, b)
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return math.sqrt(total)


def cosine_similarity_ref(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between two vectors.

    A zero vector has no direction, so its similarity to anything is defined
    as 0 instead of raising a division-by-zero error.
    """
    na, nb = norm_ref(a), norm_ref(b)
    if na < _EPS or nb < _EPS:
        return 0.0
    return dot_ref(a, b) / (na * nb)


# ---------------------------------------------------------------------------
# Vectorised implementations (NumPy, one query against many vectors)
# ---------------------------------------------------------------------------
#
# Shapes used below:
#   q : (D,)    one query            -> result shape (N,)
#   q : (M, D)  a batch of M queries -> result shape (M, N)
#   X : (N, D)  N stored vectors

def _as_2d(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array of vectors, got shape {X.shape}")
    return X


def _check_dims(q: np.ndarray, X: np.ndarray) -> None:
    if q.shape[-1] != X.shape[1]:
        raise ValueError(f"dimension mismatch: query has {q.shape[-1]}, vectors have {X.shape[1]}")


def squared_norms(X: np.ndarray) -> np.ndarray:
    """Squared length of every row: |x|^2 = x . x  ->  shape (N,)."""
    X = _as_2d(X)
    return np.einsum("ij,ij->i", X, X)


def normalize(X: np.ndarray) -> np.ndarray:
    """Scale every row to length 1. Zero rows are left as zeros.

    With unit-length vectors, cosine similarity is just a dot product, so an
    index can normalise once when vectors are inserted and use the cheaper
    dot product for every query.
    """
    X = np.asarray(X, dtype=np.float32)
    norms = np.sqrt(np.sum(X * X, axis=-1, keepdims=True))
    safe = np.where(norms < _EPS, 1.0, norms)
    return X / safe


def dot_batch(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Dot product of the query (or queries) with every row of X."""
    X = _as_2d(X)
    q = np.asarray(q, dtype=np.float32)
    _check_dims(q, X)
    return q @ X.T


def squared_euclidean_batch(
    q: np.ndarray, X: np.ndarray, x_sq_norms: np.ndarray | None = None
) -> np.ndarray:
    """Squared Euclidean distance from the query (or queries) to every row of X.

    Uses the expansion  |q - x|^2 = |q|^2 - 2 q.x + |x|^2.
    The middle term is one matrix multiply, which is far faster than building
    the (N, D) difference matrix. |x|^2 can be precomputed once at insert time
    and passed in as `x_sq_norms`.
    """
    X = _as_2d(X)
    q = np.asarray(q, dtype=np.float32)
    _check_dims(q, X)
    if x_sq_norms is None:
        x_sq_norms = squared_norms(X)
    q_sq = np.sum(q * q, axis=-1, keepdims=q.ndim == 2)
    d2 = q_sq - 2.0 * (q @ X.T) + x_sq_norms
    # Rounding can make tiny distances slightly negative; clamp them to 0.
    return np.maximum(d2, 0.0)


def euclidean_batch(
    q: np.ndarray, X: np.ndarray, x_sq_norms: np.ndarray | None = None
) -> np.ndarray:
    """Euclidean distance from the query (or queries) to every row of X."""
    return np.sqrt(squared_euclidean_batch(q, X, x_sq_norms))


def cosine_batch(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Cosine similarity between the query (or queries) and every row of X."""
    X = _as_2d(X)
    q = np.asarray(q, dtype=np.float32)
    _check_dims(q, X)
    return normalize(q) @ normalize(X).T


# ---------------------------------------------------------------------------
# Unified "higher is better" scores, used by every index
# ---------------------------------------------------------------------------

def check_metric(metric: str) -> str:
    """Return the metric name in lower case, or raise if it is unknown."""
    name = metric.lower()
    if name not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose one of {METRICS}")
    return name


def scores(
    q: np.ndarray,
    X: np.ndarray,
    metric: str,
    x_sq_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Score the query (or queries) against every row of X. Higher = more similar.

    * dot       -> dot product
    * cosine    -> cosine similarity
    * euclidean -> negative *squared* distance. Squaring keeps the same
      ordering as the real distance and skips a square root per vector.
    """
    metric = check_metric(metric)
    if metric == "dot":
        return dot_batch(q, X)
    if metric == "cosine":
        return cosine_batch(q, X)
    return -squared_euclidean_batch(q, X, x_sq_norms)


def score_to_distance(score: np.ndarray | float, metric: str) -> np.ndarray | float:
    """Convert a score from `scores()` back into the metric's natural value.

    cosine and dot are returned unchanged; euclidean becomes a real distance.
    """
    metric = check_metric(metric)
    if metric == "euclidean":
        return np.sqrt(np.maximum(-np.asarray(score), 0.0))
    return score
