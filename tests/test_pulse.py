import numpy as np

from hackathon.eval import pulse


def test_consensus_is_rank_based():
    x = np.array([[1, 1, 50], [2, 3, 30], [3, 2, 10]])
    assert np.allclose(pulse.consensus(x), [1 / 3, 2 / 3, 2 / 3])
    assert np.allclose(pulse.consensus(x * [2, 7, 1]), pulse.consensus(x))


def test_causal_features():
    stream = pulse.stream_for(2026)
    events = stream.next_batch(120)
    a = pulse.behaviour(events[:60])
    b = pulse.behaviour(events)
    assert a.shape == (60, 12)
    np.testing.assert_allclose(a, b[:60])
    assert np.isfinite(b).all()


def test_relative_timing():
    events = pulse.stream_for(2026).next_batch(250)
    x = pulse.context(events)
    assert x.shape == (250, 8)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[:200], pulse.context(events[:200]))


def test_top_budget():
    assert pulse.top(np.array([1, 2, 2]), 1, np.array([0, 1, 2])).tolist() == [False, False, True]
    assert not pulse.top(np.array([1, 2]), 0).any()
