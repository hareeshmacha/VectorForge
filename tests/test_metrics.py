import math

import numpy as np
import pytest

from vectorforge import metrics as m


# ---------------------------------------------------------------------------
# Reference versions against values worked out by hand
# ---------------------------------------------------------------------------

def test_dot_ref_hand_example():
    # 1*4 + 2*5 + 3*6 = 32
    assert m.dot_ref([1, 2, 3], [4, 5, 6]) == 32


def test_euclidean_ref_hand_example():
    # 3-4-5 right triangle
    assert m.euclidean_ref([0, 0], [3, 4]) == 5


def test_cosine_ref_hand_examples():
    assert m.cosine_similarity_ref([1, 0], [1, 0]) == pytest.approx(1.0)    # same direction
    assert m.cosine_similarity_ref([1, 0], [0, 1]) == pytest.approx(0.0)    # perpendicular
    assert m.cosine_similarity_ref([1, 0], [-1, 0]) == pytest.approx(-1.0)  # opposite
    # 45 degrees apart
    assert m.cosine_similarity_ref([1, 0], [1, 1]) == pytest.approx(1 / math.sqrt(2))


def test_cosine_ignores_length():
    assert m.cosine_similarity_ref([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)


def test_cosine_zero_vector_is_zero():
    assert m.cosine_similarity_ref([0, 0, 0], [1, 2, 3]) == 0.0


def test_ref_length_mismatch_raises():
    with pytest.raises(ValueError):
        m.dot_ref([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        m.euclidean_ref([1, 2], [1, 2, 3])


# ---------------------------------------------------------------------------
# Vectorised versions must agree with the reference versions
# ---------------------------------------------------------------------------

@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(50, 128)).astype(np.float32)
    q = rng.normal(size=128).astype(np.float32)
    return q, X


def test_dot_batch_matches_ref(data):
    q, X = data
    expected = [m.dot_ref(q.tolist(), x.tolist()) for x in X]
    np.testing.assert_allclose(m.dot_batch(q, X), expected, rtol=1e-4, atol=1e-3)


def test_euclidean_batch_matches_ref(data):
    q, X = data
    expected = [m.euclidean_ref(q.tolist(), x.tolist()) for x in X]
    np.testing.assert_allclose(m.euclidean_batch(q, X), expected, rtol=1e-4, atol=1e-3)


def test_cosine_batch_matches_ref(data):
    q, X = data
    expected = [m.cosine_similarity_ref(q.tolist(), x.tolist()) for x in X]
    np.testing.assert_allclose(m.cosine_batch(q, X), expected, rtol=1e-4, atol=1e-5)


def test_precomputed_norms_give_same_result(data):
    q, X = data
    np.testing.assert_allclose(
        m.squared_euclidean_batch(q, X, m.squared_norms(X)),
        m.squared_euclidean_batch(q, X),
    )


def test_distance_to_itself_is_zero(data):
    _, X = data
    d = m.euclidean_batch(X[7], X)
    assert d[7] == pytest.approx(0.0, abs=1e-3)
    assert np.all(d >= 0)  # never negative, even with rounding


def test_batch_of_queries_shape(data):
    _, X = data
    Q = X[:5]
    for metric in m.METRICS:
        assert m.scores(Q, X, metric).shape == (5, 50)


def test_dimension_mismatch_raises(data):
    _, X = data
    with pytest.raises(ValueError):
        m.dot_batch(np.ones(3), X)


# ---------------------------------------------------------------------------
# normalize
# ---------------------------------------------------------------------------

def test_normalize_gives_unit_length(data):
    _, X = data
    lengths = np.linalg.norm(m.normalize(X), axis=1)
    np.testing.assert_allclose(lengths, 1.0, rtol=1e-5)


def test_normalize_keeps_zero_rows():
    X = np.array([[0, 0], [3, 4]], dtype=np.float32)
    out = m.normalize(X)
    np.testing.assert_array_equal(out[0], [0, 0])
    np.testing.assert_allclose(out[1], [0.6, 0.8])


# ---------------------------------------------------------------------------
# Unified scores: higher always means more similar
# ---------------------------------------------------------------------------

def test_scores_rank_nearest_first():
    X = np.array([[10, 0], [1, 0], [0, 5]], dtype=np.float32)
    q = np.array([1, 0], dtype=np.float32)
    # Euclidean: [1, 0] is closest, so it must get the highest score.
    assert np.argmax(m.scores(q, X, "euclidean")) == 1
    # Dot product rewards length: [10, 0] wins.
    assert np.argmax(m.scores(q, X, "dot")) == 0
    # Cosine: [10, 0] and [1, 0] point the same way and tie at 1.0.
    np.testing.assert_allclose(m.scores(q, X, "cosine")[:2], [1.0, 1.0])


def test_score_to_distance_round_trip(data):
    q, X = data
    s = m.scores(q, X, "euclidean")
    np.testing.assert_allclose(m.score_to_distance(s, "euclidean"), m.euclidean_batch(q, X), rtol=1e-5)


def test_metric_names_are_case_insensitive():
    assert m.check_metric("Cosine") == "cosine"


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        m.check_metric("manhattan")
