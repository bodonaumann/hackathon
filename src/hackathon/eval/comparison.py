"""Offline, synthetic-only comparison. Never sends data to a service."""

import json
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from hackathon.contract import load_dataset
from hackathon.eval.benchmark import BENCHMARK_SCENARIOS
from hackathon.features.extract import extract_features
from hackathon.model import classifier as model
from hackathon.stream.fraud import FraudSignatureDetector
from hackathon.stream.generator import LiveEventGenerator
from hackathon.synth.generate import generate_dataset


def metrics(x, labels, truth):
    keep = labels >= 0
    k = len(np.unique(labels[keep]))
    valid = 1 < k < keep.sum()
    return {
        "k": k,
        "coverage": float(keep.mean()),
        "ari": float(adjusted_rand_score(truth, labels)),
        "silhouette": float(silhouette_score(x[keep], labels[keep])) if valid else None,
        "db": float(davies_bouldin_score(x[keep], labels[keep])) if valid else None,
    }


def fits(features, blocks, seed):
    weights = model.compute_adaptive_weights(features, blocks)
    z = model._robust_standardize(features)
    _, _, x = model._persona_space(z, weights)
    gmm, _ = model._select_gmm_by_bic(x, seed=seed)
    hybrid = model._classify_spend_persona_axis(features, z, weights, seed=seed)[0]
    km = KMeans(n_clusters=gmm.n_components, random_state=seed, n_init=10)
    density = HDBSCAN(copy=True, min_cluster_size=max(2, int(np.sqrt(len(x)))))
    return x, {
        "GMM": gmm.predict(x),
        "Hybrid": pd.factorize(hybrid)[0],
        "KMeans": km.fit_predict(x),
        "HDBSCAN": density.fit_predict(x),
    }


def stability(runs):
    scores = []
    for (i, a), (j, b) in combinations(runs, 2):
        _, u, v = np.intersect1d(i, j, return_indices=True)
        left, right = a[u], b[v]
        if all(len(np.unique(y[y >= 0])) >= 2 for y in (left, right)):
            scores.append(adjusted_rand_score(left, right))
    return float(np.mean(scores)) if scores else None


def cluster_world(root, scenario, accounts, seed, repeats):
    path, truth = root / scenario, root / f"{scenario}_truth.csv"
    generate_dataset(
        customers_n=accounts,
        months=12,
        end_ym="2026-11",
        seed=seed,
        out_dir=path,
        scenario=scenario,
        truth_out=truth,
    )
    ff = extract_features(load_dataset(path))
    x, labels = fits(ff.features, ff.blocks, seed)
    runs = {key: [] for key in labels}
    rng = np.random.default_rng(seed)
    n = len(x)
    for i in range(repeats):
        idx = np.sort(rng.choice(n, size=int(n * 0.8), replace=False))
        _, trial = fits(ff.features.iloc[idx], ff.blocks, seed + i + 1)
        for name, y in trial.items():
            runs[name].append((idx, y))
    actual = pd.read_csv(truth).set_index("account_id").loc[ff.features.index, "spend_persona"]
    return {
        name: dict(**metrics(x, y, actual), stability=stability(runs[name]))
        for name, y in labels.items()
    }


def features(events, state):
    rows = []
    for e in events:
        value = np.log1p(abs(e.amount_chf))
        previous, ts = state.get(e.account_id, (value, e.ts_ms))
        rows.append([value, value - previous, np.log1p(max(0, e.ts_ms - ts)), int(e.is_fx)])
        state[e.account_id] = (value, e.ts_ms)
    return np.array(rows)


def counts(y, pred):
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "alerts": tp + fp,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def fraud(seed):
    stream = LiveEventGenerator(
        seed=seed, scenario="baseline", accounts=100, rate_per_sec=10, start_ts_ms=1781524800000
    )
    train = stream.next_batch(3000)
    calibration = stream.next_batch(1500)
    detector = FraudSignatureDetector()
    detector.score_batch(train)
    rate = len(detector.score_batch(calibration).detections) / len(calibration)
    state = {}
    forest = IsolationForest(random_state=seed).fit(features(train, state))
    reference = -forest.score_samples(features(calibration, state))
    threshold = np.quantile(reference, 1 - rate, method="higher")
    stream.inject_fraud_wave()
    test = stream.next_batch(3000)
    score = -forest.score_samples(features(test, state))
    flagged = {d.event_id for d in detector.score_batch(test).detections}
    rules = np.array([e.event_id in flagged for e in test])
    budget = np.zeros(len(test), dtype=bool)
    budget[np.argsort(-score, kind="stable")[: len(flagged)]] = True
    truth = stream.last_truth_labels()
    y = np.array([truth[e.event_id]["is_fraud_truth"] for e in test])
    return {
        "events": len(test),
        "positives": int(y.sum()),
        "rules": counts(y, rules),
        "forest": counts(y, score > threshold),
        "forest_budget": counts(y, budget),
        "extra_tp": int((y & budget & ~rules).sum()),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--accounts", type=int, default=250)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("out/comparison.json"))
    args = parser.parse_args()
    if args.accounts < 30 or args.repeats < 2:
        parser.error("Use at least 30 accounts and 2 repeats")
    report = {
        "accounts": args.accounts,
        "repeats": args.repeats,
        "seed": args.seed,
        "fraud": {},
        "clusters": {},
    }
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        for seed in range(args.seed, args.seed + 3):
            report["fraud"][seed] = fraud(seed)
        for world in BENCHMARK_SCENARIOS:
            report["clusters"][world] = cluster_world(
                Path(tmp), world, args.accounts, args.seed, args.repeats
            )
            print(world, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
