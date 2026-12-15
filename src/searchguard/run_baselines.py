"""Run the Phase 1 baselines on ESCI and write reports from executed code.

Models: majority class, keyword overlap, BM25, TF-IDF + logistic regression.

Development (default):
    python -m searchguard.run_baselines
    - fits on train_fit; picks TF-IDF+LR's C on dev; writes reports/esci/baselines_dev.{json,md}
    - runs the unseen-product experiment; writes reports/esci/unseen_product_dev.{json,md}
    - saves the selected hyperparameters to reports/esci/selected_hyperparameters.json

Final evaluation (run once, after development is finished):
    python -m searchguard.run_baselines --final-eval
    - fits on train_fit with the saved hyperparameters; evaluates on the locked test split
    - writes reports/esci/baselines_test_locked.{json,md}; appends reports/esci/run_registry.jsonl
    - refuses to run twice for the same data fingerprint unless --repeat-reason is given
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import subprocess
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from searchguard.esci.data import load_config, load_split, manifest
from searchguard.evaluation import bootstrap as bs
from searchguard.evaluation.metrics import (LABELS, classification_metrics, expected_gain, per_query_ndcg,
                                            probabilistic_metrics)
from searchguard.models import lexical
from searchguard.models.tfidf_lr import TfidfLR, short_product
from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS

OUT = REPORTS / "esci"
C_GRID = [0.3, 1.0, 3.0]


# --------------------------------------------------------------------------- models
class Majority:
    name = "Majority class (always E)"

    def fit(self, df):
        self.p = df["esci_label"].value_counts(normalize=True).reindex(LABELS).fillna(0).values
        return self

    def proba(self, df):
        return np.tile(self.p, (len(df), 1))

    def score(self, df):
        return np.zeros(len(df))  # no ranking signal; ties broken by product_id


class Keyword:
    name = "Keyword overlap"

    def fit(self, df):
        self.map = lexical.ScoreToClass().fit(df["query_id"].values, self.score(df), df["esci_label"].values)
        return self

    def score(self, df):
        return lexical.keyword_overlap(df["query"].tolist(), short_product(df))

    def proba(self, df):
        return self.map.predict_proba(df["query_id"].values, self.score(df))


class BM25Model:
    name = "BM25"

    def fit(self, df):
        self.bm25 = lexical.BM25().fit(df["product_text"].tolist())
        self.map = lexical.ScoreToClass().fit(df["query_id"].values, self.score(df), df["esci_label"].values)
        return self

    def score(self, df):
        return self.bm25.score(df["query"].tolist(), df["product_text"].tolist())

    def proba(self, df):
        return self.map.predict_proba(df["query_id"].values, self.score(df))


class TfidfLRModel:
    name = "TF-IDF + LR"

    def __init__(self, C, seed):
        self.m = TfidfLR(C=C, seed=seed)

    def fit(self, df):
        self.m.fit(df)
        return self

    def proba(self, df):
        return self.m.predict_proba(df)

    def score(self, df, gains):
        return expected_gain(self.proba(df), gains)


# --------------------------------------------------------------------------- evaluation
def model_size_bytes(model) -> int:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.tell()


def latency(model, df, n_single: int = 200) -> dict:
    sample = df.sample(min(n_single, len(df)), random_state=0)
    singles = []
    for i in range(len(sample)):
        t = time.perf_counter()
        model.proba(sample.iloc[[i]])
        singles.append(time.perf_counter() - t)
    batch = df.sample(min(1000, len(df)), random_state=1)
    t = time.perf_counter()
    model.proba(batch)
    per_pair_batch = (time.perf_counter() - t) / len(batch)
    return {"single_pair_ms_median": round(1000 * float(np.median(singles)), 3),
            "single_pair_ms_p95": round(1000 * float(np.percentile(singles, 95)), 3),
            "batch_1000_ms_per_pair": round(1000 * per_pair_batch, 4)}


def evaluate(models: dict, fitted_times: dict, eval_df: pd.DataFrame, cfg: dict, eval_name: str,
             with_cost: bool) -> dict:
    gains = cfg["evaluation"]["gains_primary"]
    gains_alt = cfg["evaluation"]["gains_released_script"]
    qindex = pd.Index(sorted(eval_df["query_id"].unique()))
    W = bs.query_weights(len(qindex), cfg["evaluation"]["bootstrap_resamples"], cfg["evaluation"]["bootstrap_seed"])
    y = eval_df["esci_label"].values
    results, samples, preds_out = {}, {}, {}
    for key, m in models.items():
        probs = m.proba(eval_df)
        pred = np.array(LABELS)[probs.argmax(1)]
        rank_score = m.score(eval_df, gains) if isinstance(m, TfidfLRModel) else m.score(eval_df)
        d = eval_df[["query_id", "product_id", "esci_label"]].assign(score=rank_score)
        nd = per_query_ndcg(d, "score", gains).reindex(qindex)
        nd10 = per_query_ndcg(d, "score", gains, k=10).reindex(qindex)
        if isinstance(m, TfidfLRModel):
            d_alt = d.assign(score=m.score(eval_df, gains_alt))
        else:
            d_alt = d
        nd_alt = per_query_ndcg(d_alt, "score", gains_alt).reindex(qindex)
        conf_q = bs.per_query_confusion(eval_df["query_id"].values, y, pred, qindex)
        f1_s = bs.macro_f1_resamples(conf_q, W)
        nd_s = bs.mean_resamples(nd.values, W)
        cls = classification_metrics(y, pred)
        r = {
            "model": m.name,
            "classification": cls,
            "macro_f1": bs.interval(f1_s, cls["macro_f1"]),
            "probabilistic": probabilistic_metrics(probs, y),
            "ndcg_full": bs.interval(nd_s, float(np.nanmean(nd.values))),
            "ndcg_at_10": round(float(np.nanmean(nd10.values)), 4),
            "ndcg_full_released_script_gains": round(float(np.nanmean(nd_alt.values)), 4),
            "queries_with_zero_ideal_dcg": int(nd.isna().sum()),
            "ndcg_full_counting_zero_ideal_as_0": round(float(nd.fillna(0).mean()), 4),
            "train_seconds": round(fitted_times[key], 1),
        }
        if with_cost:
            r["model_size_bytes"] = model_size_bytes(m)
            r["latency_cpu"] = latency(m, eval_df)
        results[key] = r
        samples[key] = {"macro_f1": f1_s, "ndcg": nd_s}
        preds_out[key] = pd.DataFrame({"example_id": eval_df["example_id"].values, "pred": pred,
                                       "rank_score": rank_score, **{f"p_{l}": probs[:, i] for i, l in enumerate(LABELS)}})
    comps = {}
    for a, b in [("tfidf_lr", "bm25"), ("tfidf_lr", "keyword"), ("bm25", "keyword")]:
        if a in results and b in results:
            comps[f"{a} minus {b}"] = {
                "macro_f1": bs.paired_difference(samples[a]["macro_f1"], samples[b]["macro_f1"],
                                                 results[a]["macro_f1"]["point"], results[b]["macro_f1"]["point"]),
                "ndcg_full": bs.paired_difference(samples[a]["ndcg"], samples[b]["ndcg"],
                                                  results[a]["ndcg_full"]["point"], results[b]["ndcg_full"]["point"]),
            }
    pdir = ARTIFACTS / "esci" / "predictions" / eval_name
    pdir.mkdir(parents=True, exist_ok=True)
    for k, p in preds_out.items():
        p.to_parquet(pdir / f"{k}.parquet", index=False)
    return {"eval_set": eval_name, "n_rows": int(len(eval_df)), "n_queries": int(len(qindex)),
            "bootstrap": {"unit": "query", "resamples": int(W.shape[0]), "seed": cfg["evaluation"]["bootstrap_seed"]},
            "models": results, "paired_comparisons": comps, "predictions_dir": str(pdir.relative_to(ARTIFACTS.parent))}


def fit_all(train_df, cfg, C) -> tuple[dict, dict]:
    seed = cfg["subset"]["seed"]
    models = {"majority": Majority(), "keyword": Keyword(), "bm25": BM25Model(), "tfidf_lr": TfidfLRModel(C, seed)}
    times = {}
    for k, m in models.items():
        t = time.time()
        m.fit(train_df)
        times[k] = time.time() - t
        print(f"  fitted {m.name} in {times[k]:.1f}s")
    return models, times


def run_info(cfg) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    except Exception:
        commit, dirty = "unknown", None
    man = manifest(cfg)
    return {"git_commit": commit, "git_dirty": dirty, "data_fingerprint": man["input_fingerprint"],
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "hardware": f"{platform.machine()}, {__import__('os').cpu_count()} CPU, no GPU used",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# --------------------------------------------------------------------------- report writing
def md_table(res: dict) -> list:
    lines = ["| Model | Macro F1 [95% CI] | Weighted F1 | Accuracy (= micro F1) | MCC | nDCG full [95% CI] | nDCG@10 | Brier | ECE | Train s |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for r in res["models"].values():
        c, p = r["classification"], r["probabilistic"]
        f, n = r["macro_f1"], r["ndcg_full"]
        lines.append(f"| {r['model']} | {f['point']:.3f} [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}] | {c['weighted_f1']:.3f} | "
                     f"{c['accuracy']:.3f} | {c['mcc']:.3f} | {n['point']:.3f} [{n['ci95'][0]:.3f}, {n['ci95'][1]:.3f}] | "
                     f"{r['ndcg_at_10']:.3f} | {p['brier_multiclass']:.3f} | {p['ece_top_label_15_equal_mass']:.3f} | {r['train_seconds']} |")
    return lines


def per_class_table(res: dict) -> list:
    lines = ["| Model | " + " | ".join(f"{l} P / R" for l in LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for r in res["models"].values():
        c = r["classification"]
        lines.append(f"| {r['model']} | " + " | ".join(f"{c['precision'][l]:.2f} / {c['recall'][l]:.2f}" for l in LABELS) + " |")
    return lines


def write_report(res: dict, path_md, title: str, notes: list, info: dict):
    L = [f"# {title}", "", f"Generated by code at {info['utc']} (git {info['git_commit'][:10]}{' + uncommitted changes' if info['git_dirty'] else ''}); "
         f"data fingerprint {info['data_fingerprint'][:12]}; scikit-learn {info['scikit_learn']}; {info['hardware']}.", "",
         f"Evaluation set: **{res['eval_set']}**, {res['n_rows']:,} query-product pairs, {res['n_queries']:,} queries. "
         f"Intervals: query-grouped bootstrap, {res['bootstrap']['resamples']} resamples, seed {res['bootstrap']['seed']}.", ""]
    L += md_table(res) + ["", "Per-class precision / recall:", ""] + per_class_table(res)
    L += ["", "## Paired differences (same resampled queries)", "", "| Comparison | Metric | Difference [95% CI] | CI excludes 0 |", "|---|---|---|---|"]
    for k, v in res["paired_comparisons"].items():
        for met, d in v.items():
            L.append(f"| {k} | {met} | {d['point']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {'yes' if d['ci_excludes_0'] else 'no'} |")
    L += ["", "## Ranking details", "", "| Model | nDCG full, queries with zero ideal DCG excluded | Same, those queries counted as 0 | Queries excluded | nDCG with the released script's gains (S 0.01, C 0.1) |", "|---|---:|---:|---:|---:|"]
    for r in res["models"].values():
        L.append(f"| {r['model']} | {r['ndcg_full']['point']:.4f} | {r['ndcg_full_counting_zero_ideal_as_0']:.4f} | {r['queries_with_zero_ideal_dcg']} | {r['ndcg_full_released_script_gains']:.4f} |")
    if any("latency_cpu" in r for r in res["models"].values()):
        L += ["", "## Cost on this machine (CPU)", "", "| Model | Size (MB) | Single pair, median ms | Single pair, p95 ms | Batch of 1,000, ms per pair |", "|---|---:|---:|---:|---:|"]
        for r in res["models"].values():
            lt = r["latency_cpu"]
            L.append(f"| {r['model']} | {r['model_size_bytes'] / 1e6:.1f} | {lt['single_pair_ms_median']} | {lt['single_pair_ms_p95']} | {lt['batch_1000_ms_per_pair']} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    path_md.write_text("\n".join(L) + "\n")


COMMON_NOTES = [
    "nDCG gains follow the paper and the KDD Cup setting: Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0.0. "
    "The released ranking script maps Substitute to 0.01 and Complement to 0.1; that variant is shown as a sensitivity column.",
    "Ranking uses each query's official candidate list. Keyword overlap and BM25 rank by their raw score; classifiers rank by expected gain, sum of P(class) x gain.",
    "Keyword overlap and BM25 produce scores, not classes. Their classification rows use a logistic mapping from (score, gap to the query's best score, rank within the query) to class, fitted on train_fit.",
    "Accuracy equals micro F1 for single-label multiclass. The repository README's Task 2 baseline (macro F1 0.23, micro F1 0.62) is on the large version and is not comparable with this small-version subset.",
    "One seed (42). Brier and ECE are for uncalibrated probabilities; calibration is Phase 3.",
]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "esci_us_small_dev.yaml"))
    ap.add_argument("--final-eval", action="store_true")
    ap.add_argument("--repeat-reason", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    OUT.mkdir(parents=True, exist_ok=True)
    info = run_info(cfg)
    train = load_split(cfg, "train_fit")
    print(f"train_fit: {len(train):,} pairs")

    if not a.final_eval:
        dev = load_split(cfg, "dev")
        # 1. choose C for TF-IDF + LR on dev (only hyperparameter tuned in Phase 1)
        grid = {}
        for C in C_GRID:
            m = TfidfLRModel(C, cfg["subset"]["seed"]).fit(train)
            pred = np.array(LABELS)[m.proba(dev).argmax(1)]
            grid[C] = classification_metrics(dev["esci_label"].values, pred)["macro_f1"]
            print(f"  C={C}: dev macro F1 {grid[C]:.4f}")
        best_C = max(grid, key=grid.get)
        json.dump({"tfidf_lr": {"C": best_C, "dev_macro_f1_by_C": grid, "selected_on": "dev"}, **info},
                  open(OUT / "selected_hyperparameters.json", "w"), indent=2)
        # 2. full dev evaluation
        models, times = fit_all(train, cfg, best_C)
        res = evaluate(models, times, dev, cfg, "dev", with_cost=True)
        res["run"] = info
        res["tfidf_lr_C_grid_dev_macro_f1"] = grid
        json.dump(res, open(OUT / "baselines_dev.json", "w"), indent=2)
        write_report(res, OUT / "baselines_dev.md", "ESCI baselines: development split", COMMON_NOTES +
                     [f"TF-IDF + LR regularisation C chosen on dev from {C_GRID}: C = {best_C} "
                      f"(dev macro F1 by C: {', '.join(f'{k}: {v:.4f}' for k, v in grid.items())}). "
                      "Because C was chosen on dev, the dev score of TF-IDF + LR is slightly optimistic."], info)
        # 3. unseen-product experiment (product-disjoint only)
        up_tr, up_ev = load_split(cfg, "unseen_product_train"), load_split(cfg, "unseen_product_eval")
        overlap = len(set(up_tr.product_id) & set(up_ev.product_id))
        assert overlap == 0, "unseen-product experiment is not product-disjoint"
        um, ut = fit_all(up_tr, cfg, best_C)
        ures = evaluate(um, ut, up_ev, cfg, "unseen_product_eval", with_cost=False)
        ures["run"] = info
        ures["product_overlap_train_eval"] = overlap
        json.dump(ures, open(OUT / "unseen_product_dev.json", "w"), indent=2)
        write_report(ures, OUT / "unseen_product_dev.md", "ESCI unseen-product experiment (training data only)", COMMON_NOTES + [
            "Every evaluation product is absent from this experiment's training data (checked: 0 shared product_ids).",
            "Queries are NOT disjoint: every evaluation query also has other candidate products on the training side. "
            "The stricter query-and-product-disjoint variant is an extension.",
            "Built only from the official training split; the locked test split is not used.",
            "Not directly comparable with the dev table: different evaluation pairs and a larger training set.",
            "NEGATIVE FINDING: this design is confounded by query overlap. A query-only model scores far higher here than on dev "
            "(see generalisation_dev.md), so these scores do not measure generalisation to new products. "
            "Use the dev split sliced by product novelty (query- and product-unseen pairs) instead."], info)
        print((OUT / "baselines_dev.md").read_text())
        print((OUT / "unseen_product_dev.md").read_text())
        return

    # ---------------- final evaluation on the locked test split
    reg = OUT / "run_registry.jsonl"
    previous = [json.loads(l) for l in reg.read_text().splitlines()] if reg.exists() else []
    if any(r["data_fingerprint"] == info["data_fingerprint"] and r["kind"] == "final_eval_baselines" for r in previous) \
            and not a.repeat_reason:
        raise SystemExit("A final evaluation already exists for this data. Re-running needs --repeat-reason, "
                         "which is logged (protocol §4).")
    sel = json.load(open(OUT / "selected_hyperparameters.json"))
    test = load_split(cfg, "test", final_eval=True)
    models, times = fit_all(train, cfg, sel["tfidf_lr"]["C"])
    res = evaluate(models, times, test, cfg, "test_locked", with_cost=True)
    res["run"] = info
    json.dump(res, open(OUT / "baselines_test_locked.json", "w"), indent=2)
    write_report(res, OUT / "baselines_test_locked.md", "ESCI baselines: locked official test split (final evaluation)",
                 COMMON_NOTES + [f"Hyperparameters fixed before this run (C = {sel['tfidf_lr']['C']}, chosen on dev).",
                                 "Models trained on train_fit only (the dev-subset fraction of official train); "
                                 "the test split is the complete official English small-version test split."], info)
    with open(reg, "a") as f:
        f.write(json.dumps({"kind": "final_eval_baselines", **info, "repeat_reason": a.repeat_reason,
                            "macro_f1": {k: v["macro_f1"]["point"] for k, v in res["models"].items()}}) + "\n")
    print((OUT / "baselines_test_locked.md").read_text())


if __name__ == "__main__":
    main()
