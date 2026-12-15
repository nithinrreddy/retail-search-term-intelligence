"""One comparison table for every model with saved predictions (baselines + neural).

Reads artifacts/esci/predictions/<eval>/*.parquet (written by run_baselines and
run_neural), joins the labels, and reports classification, probabilistic and
ranking metrics with query-grouped bootstrap intervals; paired differences use
the same resampled queries for every model. Also slices by product novelty
(product seen / unseen in train_fit) and collects training and latency costs.

    python -m searchguard.compare_models --eval dev
    python -m searchguard.compare_models --eval test_locked   # only models with a logged final evaluation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from searchguard.esci.data import load_config, load_split
from searchguard.evaluation import bootstrap as bs
from searchguard.evaluation.metrics import LABELS, classification_metrics, per_query_ndcg, probabilistic_metrics
from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS

OUT = REPORTS / "esci"
NAMES = {"majority": "Majority class", "keyword": "Keyword overlap", "bm25": "BM25",
         "tfidf_lr": "TF-IDF + LR", "bi_encoder": "Sentence embeddings + LR", "cross_encoder": "DistilBERT cross-encoder"}
ORDER = list(NAMES)
COMPARISONS = [("cross_encoder", "tfidf_lr"), ("bi_encoder", "tfidf_lr"), ("cross_encoder", "bi_encoder"),
               ("tfidf_lr", "bm25")]
REGISTRY_KIND = {"majority": "final_eval_baselines", "keyword": "final_eval_baselines", "bm25": "final_eval_baselines",
                 "tfidf_lr": "final_eval_baselines", "bi_encoder": "final_eval_bi_encoder",
                 "cross_encoder": "final_eval_cross_encoder"}


def costs(eval_name: str) -> dict:
    out = {}
    base = OUT / ("baselines_dev.json")
    if base.exists():
        b = json.load(open(base))
        for k, r in b["models"].items():
            if "latency_cpu" in r:
                out[k] = {"train_seconds": r["train_seconds"], "size_mb": round(r["model_size_bytes"] / 1e6, 1),
                          "hardware": "CPU (2 cores)", **r["latency_cpu"]}
    for k in ["bi_encoder", "cross_encoder"]:
        f = OUT / "neural" / f"{k}_dev.json"
        if f.exists():
            r = json.load(open(f))
            hw = r["run"].get("gpu") or r["run"].get("device", "?")
            if k == "bi_encoder":
                out[k] = {"train_seconds": round(r["encode_seconds_train_and_dev"] + r["classifier_fit_seconds"], 1),
                          "size_mb": round((r["encoder_parameters"] * 4 + r["classifier_size_bytes"]) / 1e6, 1),
                          "hardware": hw, **r["latency"]}
            else:
                out[k] = {"train_seconds": r["train_seconds"], "size_mb": round(r["model_size_bytes"] / 1e6, 1),
                          "hardware": hw, **r["latency"],
                          "note": (f"trained on a CPU sample of {r['trained_on_cpu_sample_of_queries']} queries"
                                   if r.get("trained_on_cpu_sample_of_queries") else "")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, choices=["dev", "test_locked"])
    ap.add_argument("--config", default=str(CONFIGS / "esci_us_small_dev.yaml"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    gains, gains_alt = cfg["evaluation"]["gains_primary"], cfg["evaluation"]["gains_released_script"]

    pdir = ARTIFACTS / "esci" / "predictions" / a.eval
    available = [k for k in ORDER if (pdir / f"{k}.parquet").exists()]
    if a.eval == "test_locked":
        reg = OUT / "run_registry.jsonl"
        kinds = {json.loads(l)["kind"] for l in reg.read_text().splitlines()} if reg.exists() else set()
        missing = [k for k in available if REGISTRY_KIND[k] not in kinds]
        if missing:
            raise SystemExit(f"No logged final evaluation for {missing}; refusing to report test results for them.")
        df = load_split(cfg, "test", final_eval=True)
    else:
        df = load_split(cfg, "dev")
    train_products = set(load_split(cfg, "train_fit")["product_id"])
    df = df.assign(product_seen=df["product_id"].isin(train_products))

    qindex = pd.Index(sorted(df["query_id"].unique()))
    W = bs.query_weights(len(qindex), cfg["evaluation"]["bootstrap_resamples"], cfg["evaluation"]["bootstrap_seed"])
    y = df["esci_label"].values
    res, samples = {}, {}
    for k in available:
        p = pd.read_parquet(pdir / f"{k}.parquet")
        d = df.merge(p, on="example_id", how="left", validate="one_to_one")
        if d["pred"].isna().any():
            raise SystemExit(f"{k}: predictions missing for {int(d['pred'].isna().sum())} pairs")
        probs = d[[f"p_{l}" for l in LABELS]].values
        cls = classification_metrics(y, d["pred"].values)
        conf = bs.per_query_confusion(d["query_id"].values, y, d["pred"].values, qindex)
        f1_s = bs.macro_f1_resamples(conf, W)
        nd = per_query_ndcg(d.assign(score=d["rank_score"]), "score", gains).reindex(qindex)
        alt_score = probs @ np.array([gains_alt[l] for l in LABELS]) if k not in ("keyword", "bm25", "majority") else d["rank_score"]
        nd_alt = per_query_ndcg(d.assign(score=alt_score), "score", gains_alt).reindex(qindex)
        nd10 = per_query_ndcg(d.assign(score=d["rank_score"]), "score", gains, k=10).reindex(qindex)
        nd_s = bs.mean_resamples(nd.values, W)
        slices = {}
        for name, mask in [("product seen in train_fit", d["product_seen"].values),
                           ("product unseen in train_fit", ~d["product_seen"].values)]:
            c = bs.per_query_confusion(d["query_id"].values[mask], y[mask], d["pred"].values[mask], qindex)
            s = bs.macro_f1_resamples(c, W)
            slices[name] = {"pairs": int(mask.sum()),
                            **bs.interval(s, classification_metrics(y[mask], d["pred"].values[mask])["macro_f1"])}
        res[k] = {"model": NAMES[k], "classification": cls, "macro_f1": bs.interval(f1_s, cls["macro_f1"]),
                  "probabilistic": probabilistic_metrics(probs, y),
                  "ndcg_full": bs.interval(nd_s, float(np.nanmean(nd.values))),
                  "ndcg_at_10": round(float(np.nanmean(nd10.values)), 4),
                  "ndcg_full_released_script_gains": round(float(np.nanmean(nd_alt.values)), 4),
                  "by_product_novelty": slices}
        samples[k] = {"macro_f1": f1_s, "ndcg": nd_s}

    comps = {}
    for a_, b_ in COMPARISONS:
        if a_ in res and b_ in res:
            comps[f"{a_} minus {b_}"] = {
                m: bs.paired_difference(samples[a_][s], samples[b_][s], res[a_][r]["point"], res[b_][r]["point"])
                for m, s, r in [("macro_f1", "macro_f1", "macro_f1"), ("ndcg_full", "ndcg", "ndcg_full")]}
    out = {"eval_set": a.eval, "n_rows": int(len(df)), "n_queries": int(len(qindex)),
           "bootstrap": {"unit": "query", "resamples": int(W.shape[0])}, "models": res,
           "paired_comparisons": comps, "costs_from_dev_runs": costs(a.eval)}
    json.dump(out, open(OUT / f"comparison_{a.eval}.json", "w"), indent=2)
    write_md(out, OUT / f"comparison_{a.eval}.md")
    print((OUT / f"comparison_{a.eval}.md").read_text())


def write_md(out: dict, path: Path):
    title = {"dev": "development split", "test_locked": "locked official test split"}[out["eval_set"]]
    L = [f"# ESCI model comparison: {title}", "",
         f"Generated by `python -m searchguard.compare_models --eval {out['eval_set']}`. "
         f"{out['n_rows']:,} pairs, {out['n_queries']:,} queries. 95% intervals: query-grouped bootstrap "
         f"({out['bootstrap']['resamples']} resamples), the same resampled queries for every model. One training seed. "
         "Probabilities are uncalibrated.", "",
         "| Model | Macro F1 [95% CI] | Weighted F1 | Accuracy | MCC | nDCG [95% CI] | nDCG@10 | Brier | ECE |",
         "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in out["models"].values():
        c, p, f, n = r["classification"], r["probabilistic"], r["macro_f1"], r["ndcg_full"]
        L.append(f"| {r['model']} | {f['point']:.3f} [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}] | {c['weighted_f1']:.3f} | "
                 f"{c['accuracy']:.3f} | {c['mcc']:.3f} | {n['point']:.3f} [{n['ci95'][0]:.3f}, {n['ci95'][1]:.3f}] | "
                 f"{r['ndcg_at_10']:.3f} | {p['brier_multiclass']:.3f} | {p['ece_top_label_15_equal_mass']:.3f} |")
    L += ["", "Per-class precision / recall:", "", "| Model | " + " | ".join(f"{l} P / R" for l in LABELS) + " |",
          "|---|" + "---|" * len(LABELS)]
    for r in out["models"].values():
        c = r["classification"]
        L.append(f"| {r['model']} | " + " | ".join(f"{c['precision'][l]:.2f} / {c['recall'][l]:.2f}" for l in LABELS) + " |")
    L += ["", "## Paired differences", "", "| Comparison | Metric | Difference [95% CI] | CI excludes 0 |", "|---|---|---|---|"]
    for k, v in out["paired_comparisons"].items():
        a_, b_ = k.split(" minus ")
        for m, d in v.items():
            L.append(f"| {NAMES[a_]} minus {NAMES[b_]} | {m} | {d['point']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | "
                     f"{'yes' if d['ci_excludes_0'] else 'no'} |")
    L += ["", "## Macro F1 by product novelty (relative to train_fit)", "",
          "| Model | Product seen: pairs | Macro F1 [95% CI] | Product unseen: pairs | Macro F1 [95% CI] |", "|---|---:|---|---:|---|"]
    for r in out["models"].values():
        s, u = r["by_product_novelty"]["product seen in train_fit"], r["by_product_novelty"]["product unseen in train_fit"]
        L.append(f"| {r['model']} | {s['pairs']:,} | {s['point']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | "
                 f"{u['pairs']:,} | {u['point']:.3f} [{u['ci95'][0]:.3f}, {u['ci95'][1]:.3f}] |")
    if out["costs_from_dev_runs"]:
        L += ["", "## Cost (measured during the dev runs)", "",
              "| Model | Hardware | Train s | Size MB | Single pair ms (median) | Batch of 1,000: ms per pair | Note |",
              "|---|---|---:|---:|---:|---:|---|"]
        for k, c in out["costs_from_dev_runs"].items():
            L.append(f"| {NAMES[k]} | {c['hardware']} | {c['train_seconds']} | {c['size_mb']} | {c['single_pair_ms_median']} | "
                     f"{c['batch_1000_ms_per_pair']} | {c.get('note', '')} |")
        L += ["", "Hardware differs between rows (baselines on CPU here, neural models on the Colab GPU), "
              "so latencies are only comparable within the same hardware."]
    L += ["", "nDCG gains: E 1.0, S 0.1, C 0.01, I 0.0 (paper / KDD Cup). Classifiers rank by expected gain; "
          "keyword overlap and BM25 by raw score; the majority model has no ranking signal (arbitrary order)."]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
