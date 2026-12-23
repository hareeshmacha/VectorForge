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

## Running the tests

```bash
pytest
```

## Project layout

```
vectorforge/   the library
tests/         unit tests
```
