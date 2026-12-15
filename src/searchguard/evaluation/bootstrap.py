"""Query-grouped, paired bootstrap (protocol §7).

Pairs within a query are dependent, so the resampling unit is the query.
Every model is evaluated on the *same* resampled queries, so intervals for
differences are paired. Metrics are rebuilt from per-query sufficient
statistics (confusion counts, per-query nDCG), which makes 2,000 resamples
of ~9k queries take seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from searchguard.evaluation.metrics import K, encode, f1_from_confusion


def query_weights(n_queries: int, n_resamples: int, seed: int) -> np.ndarray:
    """Row b = how many times each query is drawn in resample b."""
    rng = np.random.default_rng(seed)
    W = np.empty((n_resamples, n_queries), dtype=np.int32)
    for b in range(n_resamples):
        W[b] = np.bincount(rng.integers(0, n_queries, n_queries), minlength=n_queries)
    return W


def per_query_confusion(query_ids, y_true, y_pred, query_index: pd.Index) -> np.ndarray:
    """Array (Q, K*K) of confusion counts per query, rows aligned to query_index."""
    qpos = query_index.get_indexer(query_ids)
    cell = encode(y_true) * K + encode(y_pred)
    out = np.zeros((len(query_index), K * K), dtype=np.int64)
    np.add.at(out, (qpos, cell), 1)
    return out


def macro_f1_resamples(conf_q: np.ndarray, W: np.ndarray) -> np.ndarray:
    totals = W @ conf_q  # (B, K*K)
    return np.array([f1_from_confusion(t.reshape(K, K))["macro_f1"] for t in totals])


def mean_resamples(values_q: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted mean of per-query values; NaN queries (undefined metric) are skipped."""
    ok = ~np.isnan(values_q)
    v = np.where(ok, values_q, 0.0)
    return (W @ v) / (W @ ok.astype(float))


def interval(samples: np.ndarray, point: float) -> dict:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def paired_difference(a: np.ndarray, b: np.ndarray, point_a: float, point_b: float) -> dict:
    d = a - b
    out = interval(d, point_a - point_b)
    out["share_of_resamples_le_0"] = round(float((d <= 0).mean()), 4)
    out["ci_excludes_0"] = bool(out["ci95"][0] > 0 or out["ci95"][1] < 0)
    return out
