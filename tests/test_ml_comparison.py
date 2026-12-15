import numpy as np

from hackathon.eval import comparison as lab


def test_noise_coverage_and_invalid_clusters():
    x = np.array([[0], [1], [10], [11], [50]])
    result = lab.metrics(x, np.array([0, 0, 1, 1, -1]), np.array([1, 1, 0, 0, 0]))
    assert result["coverage"] == 0.8
    assert result["ari"] < 1
    assert result["silhouette"] > 0
    assert result["db"] > 0
    empty = lab.metrics(x, np.full(5, -1), np.arange(5))
    assert empty["silhouette"] is None and empty["db"] is None


def test_fraud_budget_and_reproducibility():
    report = lab.fraud(43)
    assert report and report == lab.fraud(43)
    assert report["rules"]["alerts"] == report["forest_budget"]["alerts"] > 0
    for name in ("forest", "rules", "forest_budget"):
        m = report[name]
        assert m["tp"] + m["fp"] == m["alerts"]
        assert m["tp"] + m["fn"] == report["positives"] > 0


def test_segmentation(tmp_path):
    result = lab.cluster_world(tmp_path, "baseline", 60, 42, 3)
    assert set(result) == {"GMM", "Hybrid", "KMeans", "HDBSCAN"}
    for row in result.values():
        assert -1 <= row["ari"] <= 1
        assert row["stability"] is None or -1 <= row["stability"] <= 1


def test_stability_is_invariant_to_relabeling_and_skips_empty():
    idx = np.arange(4)
    assert lab.stability([(idx, np.array([0, 0, 1, 1])), (idx, np.array([1, 1, 0, 0]))]) == 1
    assert lab.stability([(idx, np.full(4, -1)), (idx, np.full(4, -1))]) is None


def test_future_events_do_not_change_prior_features():
    stream = lab.LiveEventGenerator(
        seed=9, scenario="baseline", accounts=5, rate_per_sec=10, start_ts_ms=1781524800000
    )
    events = stream.next_batch(80)
    state = {}
    prior = lab.features(events[:40], state)
    later = lab.features(events[40:], state)
    np.testing.assert_array_equal(np.vstack([prior, later]), lab.features(events, {}))
