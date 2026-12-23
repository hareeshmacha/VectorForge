# VectorForge

A vector search engine built from scratch in Python and NumPy.

VectorForge stores high-dimensional vectors and finds the ones most similar to a query. It has an exact brute-force search as the baseline, and approximate nearest-neighbour (ANN) indexes that trade a little accuracy for much faster search.

> Work in progress. This README grows as features are added.

## Installation

Requires Python 3.10 or newer.

```bash
git clone <repository-url>
cd VectorForge
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

## Similarity metrics

VectorForge supports three metrics, all implemented from scratch in [`vectorforge/metrics.py`](vectorforge/metrics.py):

| Metric | Formula | More similar when |
|---|---|---|
| `dot` | a · b | higher |
| `cosine` | (a · b) / (‖a‖ ‖b‖) | higher (range −1 to 1) |
| `euclidean` | √Σ (aᵢ − bᵢ)² | lower |

Each metric has a plain-Python reference version (used as ground truth in the tests) and a vectorised NumPy version that compares a query against many vectors at once:

```python
import numpy as np
from vectorforge import metrics

X = np.random.rand(1000, 128).astype(np.float32)   # 1000 stored vectors
q = np.random.rand(128).astype(np.float32)         # one query

metrics.cosine_batch(q, X)      # shape (1000,)
metrics.euclidean_batch(q, X)   # shape (1000,)
metrics.scores(q, X, "euclidean")  # "higher is better" scores, used by the indexes
```

## Storing vectors

[`VectorStore`](vectorforge/store.py) holds vectors with unique IDs, a fixed dimension and optional metadata:

```python
import numpy as np
from vectorforge.store import VectorStore

store = VectorStore(dim=128)

# one at a time
store.add("song-1", np.random.rand(128), metadata={"genre": "rock"})

# or in bulk
ids = [f"song-{i}" for i in range(2, 1002)]
store.add_batch(ids, np.random.rand(1000, 128))

store.get("song-1")            # the vector
store.get_metadata("song-1")   # {"genre": "rock"}
store.delete("song-1")         # marks it as deleted
len(store)                     # 1000 live vectors
store.compact()                # reclaims space from deleted rows
```

Vectors live in one contiguous float32 matrix that doubles its capacity when full. Deletes only mark a row, so row numbers used by the indexes never shift.

## Running the tests

```bash
pytest
```

## Project layout

```
vectorforge/   the library
tests/         unit tests
```
