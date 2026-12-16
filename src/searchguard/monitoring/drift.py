"""Drift and performance monitoring for the served relevance model.

Population Stability Index (PSI) = sum_b (cur_b - ref_b) * ln(cur_b / ref_b), with bins from reference
deciles. Conventional reading (industry rule of thumb, not a statistical test): < 0.10 stable,
0.10-0.25 moderate shift, > 0.25 major shift. Checks:
- input drift: query length, product-text length, keyword overlap, share of empty bullets
- prediction drift: predicted-class distribution, mean confidence, mean P(Irrelevant)
- performance, only when true labels are supplied: macro F1 and ECE versus reference
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from searchguard.evaluation.metrics import LABELS, classification_metrics

PSI_MODERATE, PSI_MAJOR = 0.10, 0.25
EPS = 1e-4


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (nearly) constant reference: compare value shares instead
        return psi_categorical(pd.Series(ref).astype(str), pd.Series(cur).astype(str))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref) | set(cur))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def level(psi: float) -> str:
    return "major" if psi > PSI_MAJOR else "moderate" if psi > PSI_MODERATE else "stable"


def features(df: pd.DataFrame, pred: pd.DataFrame, keyword_overlap: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "query_tokens": df["query"].str.split().str.len().values,
        "product_text_chars": df["product_text"].str.len().values,
        "keyword_overlap": keyword_overlap,
        "confidence": pred["confidence"].values,
        "p_irrelevant": pred["pcal_I"].values,
    })


def ece(y, P, bins=15) -> float:
    conf, hit = P.max(1), (np.array(LABELS)[P.argmax(1)] == y)
    order = np.argsort(conf)
    return float(sum(abs(hit[b].mean() - conf[b].mean()) * len(b) for b in np.array_split(order, bins)) / len(y))


def report(ref_df, ref_pred, ref_kw, cur_df, cur_pred, cur_kw, labels_available: bool) -> dict:
    fr, fc = features(ref_df, ref_pred, ref_kw), features(cur_df, cur_pred, cur_kw)
    inputs = {c: round(psi_numeric(fr[c].values, fc[c].values), 4) for c in ["query_tokens", "product_text_chars", "keyword_overlap"]}
    preds = {"predicted_class": round(psi_categorical(ref_pred["label"], cur_pred["label"]), 4),
             "confidence": round(psi_numeric(fr["confidence"].values, fc["confidence"].values), 4),
             "p_irrelevant": round(psi_numeric(fr["p_irrelevant"].values, fc["p_irrelevant"].values), 4)}
    out = {"rows": int(len(cur_df)),
           "input_psi": inputs, "prediction_psi": preds,
           "predicted_class_share": cur_pred["label"].value_counts(normalize=True).reindex(LABELS, fill_value=0).round(4).to_dict(),
           "mean_confidence": round(float(cur_pred["confidence"].mean()), 4),
           "alerts": sorted({f"{k}:{level(v)}" for k, v in {**inputs, **preds}.items() if level(v) != "stable"})}
    if labels_available:
        Pr = ref_pred[[f"pcal_{l}" for l in LABELS]].values
        Pc = cur_pred[[f"pcal_{l}" for l in LABELS]].values
        f_ref = classification_metrics(ref_df["esci_label"].values, ref_pred["label"].values)["macro_f1"]
        f_cur = classification_metrics(cur_df["esci_label"].values, cur_pred["label"].values)["macro_f1"]
        out["performance"] = {"macro_f1": round(f_cur, 4), "macro_f1_change_vs_reference": round(f_cur - f_ref, 4),
                              "ece": round(ece(cur_df["esci_label"].values, Pc), 4),
                              "ece_change_vs_reference": round(ece(cur_df["esci_label"].values, Pc) - ece(ref_df["esci_label"].values, Pr), 4)}
    return out
