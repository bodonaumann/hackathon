"""Compare Pulse-style ranking with the existing detector on unseen event windows."""

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from hackathon.eval.comparison import counts, features
from hackathon.stream.fraud import FraudSignatureDetector
from hackathon.stream.generator import LiveEventGenerator


def stream_for(seed):
    return LiveEventGenerator(
        seed=seed, scenario="baseline", accounts=100, rate_per_sec=10, start_ts_ms=1781524800000
    )


def consensus(x):
    return np.median(rankdata(x, method="average", axis=0) / len(x), axis=1)


def behaviour(events):
    """Account-level history only. Use prior account median for unseen groups."""
    history = defaultdict(list)
    counter = Counter()
    rows = []
    for e in events:
        dt = datetime.fromtimestamp(e.ts_ms / 1000, UTC)
        a = e.account_id
        m = (a, "merchant", str(e.payload.get("merchant_name") or ""))
        t = (a, "type", str(e.payload.get("txn_type_code") or ""))
        amount = abs(e.amount_chf)
        day = (a, dt.date())
        counter[day] += 1
        counter[m, day] += 1
        ratios = [
            np.log((amount + 1e-6) / (median(history[k] or history[a] or [amount]) + 1e-6))
            for k in (m, t)
        ]
        calendar = []
        for v, period in [(dt.month - 1, 12), (dt.weekday(), 7), (dt.day - 1, 31)]:
            angle = 2 * np.pi * v / period
            calendar.extend([np.sin(angle), np.cos(angle)])
        rows.append(
            [
                np.log1p(amount),
                *ratios,
                np.log1p(len(history[m]) + 1),
                counter[day],
                counter[m, day],
                *calendar,
            ]
        )
        for k in (a, m, t):
            history[k].append(amount)
    return np.array(rows)


def context(events):
    """Four original features plus history-relative timing, amount and location."""
    base = features(events, {})
    history = defaultdict(list)
    gaps = defaultdict(list)
    last_city = {}
    rows = []
    for e, (amount, delta, gap, fx) in zip(events, base, strict=True):
        key = e.account_id
        city = e.payload.get("merchant_city")
        typical = median(gaps[key]) if gaps[key] else gap
        changed = float(city != last_city.get(key, city))
        rows.append(
            [
                amount,
                delta,
                gap,
                fx,
                amount - median(history[key] or [amount]),
                gap - typical,
                changed,
                changed / (1 + gap),
            ]
        )
        if history[key]:
            gaps[key].append(gap)
        last_city[key] = city
        history[key].append(amount)
    return np.asarray(rows)


def _rank_window(x):
    train = RobustScaler().fit(x[:3000])
    a = train.transform(x[:3000])
    test = train.transform(x[4500:])
    forest = IsolationForest(n_estimators=300, random_state=42).fit(a)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(a)
    pca = PCA(n_components=0.95, svd_solver="full").fit(a)
    err = np.mean((test - pca.inverse_transform(pca.transform(test))) ** 2, axis=1)
    raw = np.column_stack([-forest.score_samples(test), -lof.score_samples(test), err])
    ranks = rankdata(raw, axis=0) / len(test)
    return raw, ranks, int(pca.n_components_)


def scores(x):
    raw, ranks, components = _rank_window(x)
    return raw, consensus(raw), (ranks >= 0.9).sum(axis=1), components


LIVE_WINDOW = 4600  # EVAL-3 fit + gap + latest 100 transactions


def _review_row(event):
    return {
        "event_id": event.event_id,
        "ts_ms": event.ts_ms,
        "account_id": event.account_id,
        "amount_chf": event.amount_chf,
        "merchant": str(
            event.payload.get("merchant_name")
            or event.payload.get("txn_semantic")
            or event.txn_role
        ).replace("_", " "),
        "city": str(event.payload.get("merchant_city") or ""),
        "flagged": event.is_fraud_suspect,
        "score": event.fraud_score,
        "signatures": list(event.fraud_signatures),
        "drivers": event.payload.get("fraud_drivers", []) if event.is_fraud_suspect else [],
    }


def live_review(store):
    """Score a bounded snapshot away from the ingestion and SSE paths."""
    events = store.recent_events(LIVE_WINDOW)
    result = {
        "status": "warming",
        "available": len(events),
        "required": LIVE_WINDOW,
        "scored": [],
        "recent_flags": [_review_row(ev) for _, ev in store.recent_fraud_events(limit=30)],
    }
    if len(events) < LIVE_WINDOW:
        return result
    ordered = [ev for _, ev in reversed(events)]
    x = behaviour(ordered)
    if not np.ptp(x[:3000], axis=0).any():
        result["status"] = "constant"
        return result
    _, ranks, _ = _rank_window(x)
    rows = []
    for event, vector, rank in zip(ordered[4500:], x[4500:], ranks, strict=True):
        percentiles = np.round(rank * 100, 2).tolist()
        rows.append(
            {
                **_review_row(event),
                "percentiles": percentiles,
                "consensus": median(percentiles),
                "anomaly": median(percentiles) >= 90,
                "daily_count": int(vector[4]),
                "merchant_count": int(vector[5]),
                "amount_ratio": round(float(np.exp(vector[2])), 2),
            }
        )
    return {**result, "status": "ready", "scored": rows[::-1]}


def top(score, n, agreement=None):
    if agreement is None:
        agreement = np.zeros(len(score))
    order = np.lexsort((np.arange(len(score)), -agreement, -score))
    mask = np.zeros(len(score), dtype=bool)
    mask[order[:n]] = True
    return mask


def run(seed):
    stream = stream_for(seed)
    train = stream.next_batch(3000)
    cal = stream.next_batch(1500)
    stream.inject_fraud_wave()
    test = stream.next_batch(3000)
    detector = FraudSignatureDetector()
    detector.score_batch(train)
    detector.score_batch(cal)
    flags = {d.event_id for d in detector.score_batch(test).detections}
    rules = np.array([e.event_id in flags for e in test])
    events = train + cal + test
    base = features(events, {})
    baseline = IsolationForest(random_state=seed).fit(base[:3000])
    predictions = {
        "rules": rules,
        "original_IF": top(-baseline.score_samples(base[4500:]), len(flags)),
    }
    geometry = {}
    for key, x in [("same4", base), ("pulse12", behaviour(events)), ("context8", context(events))]:
        raw, combined, agreement, components = scores(x)
        geometry[key] = {
            "pca_components": components,
            "varying": int(np.sum(np.ptp(x, axis=0) > 0)),
        }
        for j, name in enumerate(["IF", "LOF", "PCA"]):
            predictions[key + "_" + name] = top(raw[:, j], len(flags))
        predictions[key + "_ensemble"] = top(combined, len(flags), agreement)
    truth = stream.last_truth_labels()
    y = np.array([truth[e.event_id]["is_fraud_truth"] for e in test])
    return {
        "geometry": geometry,
        "models": {
            k: {**counts(y, p), "extra": int((y & p & ~rules).sum())}
            for k, p in predictions.items()
        },
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        data = {seed: run(seed) for seed in range(2026, 2032)}
    path = Path("out/pulse.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(path)
