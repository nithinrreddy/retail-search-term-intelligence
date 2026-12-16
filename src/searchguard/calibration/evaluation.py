"""Calibration, selective-prediction and decision-cost evaluation.

Bootstrap: query-grouped and paired, like the rest of the project. ECE needs bins;
bin edges (equal-mass on the evaluated predictions' confidence) are fixed from the
full evaluation sample and kept for every resample, so each resample only re-weights
per-query bin sums. This is stated in the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from searchguard.evaluation.metrics import LABELS, K, encode, f1_from_confusion

# ----------------------------------------------------------------------------- per-row quantities


def brier_rows(probs, y_idx):
    onehot = np.eye(K)[y_idx]
    return ((probs - onehot) ** 2).sum(1)


def logloss_rows(probs, y_idx, eps=1e-15):
    return -np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], eps, 1.0))


def equal_mass_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    return qs


def bin_index(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def ece_from_sums(count, conf_sum, hit_sum):
    """count/conf_sum/hit_sum: arrays (..., n_bins). ECE = sum_b n_b/N |acc_b - conf_b|."""
    n = count.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(count > 0, np.abs(hit_sum / count - conf_sum / count), 0.0)
    return (count / n * gap).sum(-1)


def top_label_ece(probs, y_idx, n_bins=15):
    conf, hit = probs.max(1), (probs.argmax(1) == y_idx).astype(float)
    b = bin_index(conf, equal_mass_edges(conf, n_bins))
    c = np.bincount(b, minlength=n_bins).astype(float)
    return float(ece_from_sums(c, np.bincount(b, conf, n_bins), np.bincount(b, hit, n_bins)))


def classwise_ece(probs, y_idx, n_bins=15):
    vals = []
    for k in range(K):
        p, hit = probs[:, k], (y_idx == k).astype(float)
        b = bin_index(p, equal_mass_edges(p, n_bins))
        c = np.bincount(b, minlength=n_bins).astype(float)
        vals.append(float(ece_from_sums(c, np.bincount(b, p, n_bins), np.bincount(b, hit, n_bins))))
    return float(np.mean(vals))


def summary(probs, y_labels, n_bins=15) -> dict:
    y = encode(y_labels)
    pred = probs.argmax(1)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y, pred), 1)
    f = f1_from_confusion(cm)
    return {"ece_top_label": top_label_ece(probs, y, n_bins), "ece_classwise": classwise_ece(probs, y, n_bins),
            "brier_multiclass": float(brier_rows(probs, y).mean()), "log_loss": float(logloss_rows(probs, y).mean()),
            "accuracy": f["accuracy"], "macro_f1": f["macro_f1"]}


# ----------------------------------------------------------------------------- bootstrap


class QueryBootstrap:
    """Per-query sufficient statistics -> paired resampled metrics."""

    def __init__(self, query_ids, W, qindex):
        self.qpos = qindex.get_indexer(query_ids)
        self.W = W
        self.Q = len(qindex)

    def _qsum(self, values):
        return np.bincount(self.qpos, weights=values, minlength=self.Q)

    def mean(self, row_values):
        """Resampled mean of a per-row quantity (Brier, log loss, accuracy, cost...)."""
        return (self.W @ self._qsum(row_values)) / (self.W @ self._qsum(np.ones(len(row_values))))

    def ece(self, probs, y_idx, n_bins, edges=None):
        conf, hit = probs.max(1), (probs.argmax(1) == y_idx).astype(float)
        edges = equal_mass_edges(conf, n_bins) if edges is None else edges
        b = bin_index(conf, edges)
        stats = []
        for vals in [np.ones_like(conf), conf, hit]:
            m = np.zeros((self.Q, n_bins))
            np.add.at(m, (self.qpos, b), vals)
            stats.append(self.W @ m)
        return ece_from_sums(*stats)

    def macro_f1(self, y_idx, pred_idx):
        m = np.zeros((self.Q, K * K))
        np.add.at(m, (self.qpos, y_idx * K + pred_idx), 1)
        tot = self.W @ m
        return np.array([f1_from_confusion(t.reshape(K, K))["macro_f1"] for t in tot])


def ci(samples, point) -> dict:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def diff(a, b, pa, pb) -> dict:
    d = ci(a - b, pa - pb)
    d["ci_excludes_0"] = bool(d["ci95"][0] > 0 or d["ci95"][1] < 0)
    return d


# ----------------------------------------------------------------------------- selective prediction


def risk_coverage(probs, y_idx, n_points=101) -> pd.DataFrame:
    """Accept the most confident pairs first; risk = error rate among accepted pairs."""
    conf = probs.max(1)
    err = (probs.argmax(1) != y_idx).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(err[order])
    n = len(conf)
    cov = np.linspace(0.01, 1.0, n_points)
    k = np.maximum((cov * n).astype(int), 1)
    return pd.DataFrame({"coverage": cov, "risk": cum_err[k - 1] / k})


def aurc(probs, y_idx) -> float:
    conf = probs.max(1)
    err = (probs.argmax(1) != y_idx).astype(float)
    order = np.argsort(-conf, kind="stable")
    return float((np.cumsum(err[order]) / np.arange(1, len(err) + 1)).mean())


def review_threshold(calib_probs, budget: float) -> float:
    """Confidence below which a pair goes to review, so that `budget` of calib pairs are reviewed."""
    return float(np.quantile(calib_probs.max(1), budget))


# ----------------------------------------------------------------------------- decision costs


def cost_vectors(costs: dict):
    keep = np.array([costs["keep"][l] for l in LABELS])
    excl = np.array([costs["exclude"][l] for l in LABELS])
    return keep, excl


def decide(probs, costs: dict, policy: str, review_mask=None):
    """Return action per pair: 0 keep, 1 exclude, 2 review."""
    keep_c, excl_c = cost_vectors(costs)
    if policy == "argmax":  # exclude when the predicted class is Irrelevant
        act = (probs.argmax(1) == LABELS.index("I")).astype(int)
    elif policy == "expected_cost":  # choose the action with the lower expected cost under the probabilities
        act = (probs @ excl_c < probs @ keep_c).astype(int)
    else:
        raise ValueError(policy)
    if review_mask is not None:
        act = np.where(review_mask, 2, act)
    return act


def realised_cost(actions, y_idx, costs: dict, review_cost: float) -> np.ndarray:
    keep_c, excl_c = cost_vectors(costs)
    best = np.minimum(keep_c, excl_c)[y_idx]  # a reviewer is assumed to pick the cheaper action
    return np.select([actions == 0, actions == 1, actions == 2],
                     [keep_c[y_idx], excl_c[y_idx], best + review_cost])
