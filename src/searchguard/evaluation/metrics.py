"""Classification, probabilistic and ranking metrics for ESCI (protocol §6).

Label order is fixed everywhere: E, S, C, I.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, matthews_corrcoef

LABELS = ["E", "S", "C", "I"]
K = len(LABELS)


def encode(labels) -> np.ndarray:
    idx = {l: i for i, l in enumerate(LABELS)}
    return np.array([idx[l] for l in labels], dtype=np.int64)


def f1_from_confusion(cm: np.ndarray) -> dict:
    """cm[true, pred]. Returns per-class precision/recall/F1, macro/weighted F1, accuracy."""
    cm = cm.astype(float)
    tp = np.diag(cm)
    pred_tot, true_tot = cm.sum(0), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_tot > 0, tp / pred_tot, 0.0)
        rec = np.where(true_tot > 0, tp / true_tot, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    support = true_tot
    return {
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "accuracy": float(tp.sum() / cm.sum()),  # equals micro F1 for single-label multiclass
        "precision": dict(zip(LABELS, prec.round(4).tolist())),
        "recall": dict(zip(LABELS, rec.round(4).tolist())),
        "f1": dict(zip(LABELS, f1.round(4).tolist())),
        "support": dict(zip(LABELS, support.astype(int).tolist())),
    }


def classification_metrics(y_true, y_pred) -> dict:
    yt, yp = encode(y_true), encode(y_pred)
    cm = confusion_matrix(yt, yp, labels=range(K))
    out = f1_from_confusion(cm)
    out["mcc"] = float(matthews_corrcoef(yt, yp))
    out["confusion_matrix"] = {"order": LABELS, "rows_true_cols_pred": cm.tolist()}
    return out


def multiclass_brier(probs: np.ndarray, y_true) -> float:
    """(1/N) sum_i sum_k (p_ik - y_ik)^2 with one-hot y over K classes. Range [0, 2]."""
    onehot = np.eye(K)[encode(y_true)]
    return float(((probs - onehot) ** 2).sum(1).mean())


def log_loss(probs: np.ndarray, y_true, eps: float = 1e-15) -> float:
    p = np.clip(probs[np.arange(len(probs)), encode(y_true)], eps, 1.0)
    return float(-np.log(p).mean())


def ece_top_label(probs: np.ndarray, y_true, n_bins: int = 15) -> float:
    """Top-label ECE with equal-mass bins: sum_b (n_b/N) |acc_b - conf_b|."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == encode(y_true)).astype(float)
    order = np.argsort(conf, kind="stable")
    bins = np.array_split(order, n_bins)
    n = len(conf)
    return float(sum(len(b) / n * abs(correct[b].mean() - conf[b].mean()) for b in bins if len(b)))


def probabilistic_metrics(probs: np.ndarray, y_true) -> dict:
    return {"brier_multiclass": multiclass_brier(probs, y_true),
            "log_loss": log_loss(probs, y_true),
            "ece_top_label_15_equal_mass": ece_top_label(probs, y_true)}


def per_query_ndcg(df: pd.DataFrame, score_col: str, gains: dict, k: int | None = None) -> pd.Series:
    """nDCG per query with graded gains. Discount 1/log2(rank + 1).

    Ties in score are broken deterministically by product_id (descending).
    Queries whose ideal DCG is 0 (no candidate with positive gain) return NaN;
    callers report how many there are.
    """
    g = df["esci_label"].map(gains).astype(float).values
    d = pd.DataFrame({"q": df["query_id"].values, "s": df[score_col].values,
                      "pid": df["product_id"].values, "g": g})
    d = d.sort_values(["q", "s", "pid"], ascending=[True, False, False], kind="mergesort")
    d["rank"] = d.groupby("q").cumcount() + 1
    d["disc"] = 1.0 / np.log2(d["rank"] + 1.0)
    if k is not None:
        d.loc[d["rank"] > k, "disc"] = 0.0
    dcg = (d["g"] * d["disc"]).groupby(d["q"]).sum()
    ideal = d.sort_values(["q", "g"], ascending=[True, False], kind="mergesort")
    ideal["rank"] = ideal.groupby("q").cumcount() + 1
    ideal["disc"] = 1.0 / np.log2(ideal["rank"] + 1.0)
    if k is not None:
        ideal.loc[ideal["rank"] > k, "disc"] = 0.0
    idcg = (ideal["g"] * ideal["disc"]).groupby(ideal["q"]).sum()
    return (dcg / idcg.replace(0.0, np.nan)).rename("ndcg")


def expected_gain(probs: np.ndarray, gains: dict) -> np.ndarray:
    """Ranking score for a classifier: sum_k P(class k) * gain(k)."""
    return probs @ np.array([gains[l] for l in LABELS])
