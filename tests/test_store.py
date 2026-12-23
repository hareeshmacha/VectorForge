import numpy as np
import pytest

from vectorforge.store import VectorStore


def rand(n, dim=8, seed=0):
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


# ---------------------------------------------------------------------------
# Creating a store
# ---------------------------------------------------------------------------

def test_new_store_is_empty():
    s = VectorStore(dim=4)
    assert len(s) == 0
    assert s.size == 0
    assert s.vectors.shape == (0, 4)


@pytest.mark.parametrize("bad_dim", [0, -3, 2.5, "8"])
def test_invalid_dim_raises(bad_dim):
    with pytest.raises(ValueError):
        VectorStore(dim=bad_dim)


# ---------------------------------------------------------------------------
# Adding vectors
# ---------------------------------------------------------------------------

def test_add_and_get_single_vector():
    s = VectorStore(dim=3)
    row = s.add("a", [1.0, 2.0, 3.0], {"lang": "en"})
    assert row == 0
    assert "a" in s
    np.testing.assert_array_equal(s.get("a"), [1, 2, 3])
    assert s.get_metadata("a") == {"lang": "en"}


def test_add_batch_assigns_consecutive_rows():
    s = VectorStore(dim=8)
    X = rand(5)
    rows = s.add_batch(["v0", "v1", "v2", "v3", "v4"], X)
    np.testing.assert_array_equal(rows, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(s.vectors, X)
    assert s.ids() == ["v0", "v1", "v2", "v3", "v4"]


def test_integer_ids_work():
    s = VectorStore(dim=2)
    s.add(101, [1, 1])
    assert s.row_of(101) == 0
    assert s.id_of(0) == 101


def test_capacity_doubles_when_full():
    s = VectorStore(dim=8, initial_capacity=4)
    X = rand(10)
    s.add_batch(range(10), X)
    assert s.capacity == 16  # 4 -> 8 -> 16
    np.testing.assert_array_equal(s.vectors, X)  # nothing lost while growing


def test_many_single_adds_keep_data():
    s = VectorStore(dim=8, initial_capacity=1)
    X = rand(100)
    for i, x in enumerate(X):
        s.add(i, x)
    np.testing.assert_array_equal(s.vectors, X)


def test_sq_norms_are_cached_correctly():
    s = VectorStore(dim=8)
    X = rand(20)
    s.add_batch(range(20), X)
    np.testing.assert_allclose(s.sq_norms, np.sum(X * X, axis=1), rtol=1e-5)


# ---------------------------------------------------------------------------
# Validation: a bad add must change nothing
# ---------------------------------------------------------------------------

def test_wrong_dimension_raises():
    s = VectorStore(dim=3)
    with pytest.raises(ValueError):
        s.add("a", [1, 2])


def test_nan_is_rejected():
    s = VectorStore(dim=2)
    with pytest.raises(ValueError):
        s.add("a", [1.0, float("nan")])


def test_duplicate_id_raises():
    s = VectorStore(dim=2)
    s.add("a", [1, 2])
    with pytest.raises(KeyError):
        s.add("a", [3, 4])


def test_duplicate_inside_batch_leaves_store_unchanged():
    s = VectorStore(dim=8)
    with pytest.raises(KeyError):
        s.add_batch(["x", "y", "x"], rand(3))
    assert len(s) == 0 and s.size == 0


def test_id_count_mismatch_raises():
    s = VectorStore(dim=8)
    with pytest.raises(ValueError):
        s.add_batch(["a", "b"], rand(3))


def test_metadata_must_be_dict():
    s = VectorStore(dim=2)
    with pytest.raises(TypeError):
        s.add("a", [1, 2], metadata="not a dict")


def test_stored_data_cannot_be_changed_from_outside():
    s = VectorStore(dim=2)
    original = np.array([1.0, 2.0], dtype=np.float32)
    meta = {"tag": "x"}
    s.add("a", original, meta)

    original[0] = 99      # change the caller's array
    meta["tag"] = "y"     # change the caller's dict
    s.get("a")[0] = 99    # change the returned copy
    assert s.get("a")[0] == 1.0
    assert s.get_metadata("a") == {"tag": "x"}
    with pytest.raises(ValueError):
        s.vectors[0, 0] = 5  # the view is read-only


# ---------------------------------------------------------------------------
# Deleting
# ---------------------------------------------------------------------------

def test_delete_marks_row_but_keeps_positions():
    s = VectorStore(dim=8)
    X = rand(4)
    s.add_batch(["a", "b", "c", "d"], X)
    row = s.delete("b")

    assert row == 1
    assert len(s) == 3            # live vectors
    assert s.size == 4            # rows still in use
    assert "b" not in s
    assert s.is_deleted(1)
    np.testing.assert_array_equal(s.live_mask, [True, False, True, True])
    np.testing.assert_array_equal(s.live_rows(), [0, 2, 3])
    assert s.row_of("c") == 2     # other rows did not move


def test_get_deleted_raises():
    s = VectorStore(dim=2)
    s.add("a", [1, 2])
    s.delete("a")
    with pytest.raises(KeyError):
        s.get("a")
    with pytest.raises(KeyError):
        s.delete("a")


def test_deleted_id_can_be_reused():
    s = VectorStore(dim=2)
    s.add("a", [1, 2])
    s.delete("a")
    row = s.add("a", [5, 6])
    assert row == 1
    np.testing.assert_array_equal(s.get("a"), [5, 6])


# ---------------------------------------------------------------------------
# Compacting
# ---------------------------------------------------------------------------

def test_compact_removes_deleted_rows():
    s = VectorStore(dim=8)
    X = rand(5)
    s.add_batch(["a", "b", "c", "d", "e"], X, [{"i": i} for i in range(5)])
    s.delete("b")
    s.delete("d")

    old_to_new = s.compact()

    np.testing.assert_array_equal(old_to_new, [0, -1, 1, -1, 2])
    assert s.size == 3 and len(s) == 3 and s.num_deleted == 0
    np.testing.assert_array_equal(s.vectors, X[[0, 2, 4]])
    assert s.ids() == ["a", "c", "e"]
    assert s.row_of("e") == 2
    assert s.get_metadata("e") == {"i": 4}
    np.testing.assert_allclose(s.sq_norms, np.sum(X[[0, 2, 4]] ** 2, axis=1), rtol=1e-5)


def test_add_after_compact():
    s = VectorStore(dim=2)
    s.add_batch(["a", "b"], np.array([[1, 1], [2, 2]]))
    s.delete("a")
    s.compact()
    s.add("c", [3, 3])
    assert s.ids() == ["b", "c"]
    assert s.row_of("c") == 1


def test_memory_bytes_grows_with_capacity():
    s = VectorStore(dim=128, initial_capacity=10)
    before = s.memory_bytes()
    s.add_batch(range(100), rand(100, dim=128))
    assert s.memory_bytes() > before
    assert s.memory_bytes() >= 100 * 128 * 4  # at least the raw float32 data
