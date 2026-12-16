"""Phase 3: calibration, selective prediction and decision costs.

Stage 1, calib only (no test data):
    python -m searchguard.run_calibration --stage calib
  - makes TF-IDF + LR calib predictions if missing (refit with its fixed C; checked against saved dev predictions)
  - for each model and method: honest calib estimate by query-grouped cross-fitting, then a final fit on all of calib
  - review threshold for the configured budget, set on calib
  - writes reports/esci/calibration/calib_stage.{json,md}; saves calibrators to artifacts/esci/calibration/

Stage 2, once, on the locked test split:
    python -m searchguard.run_calibration --final-eval
  - applies the saved calibrators to the saved test predictions (models are not re-run)
  - calibration metrics with paired query-grouped bootstrap, argmax check, non-inferiority check,
    reliability diagrams, risk-coverage curves, review policy, decision costs
  - writes reports/esci/calibration/test_locked.{json,md} and PNG figures; appends to the run registry
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import yaml

from searchguard.calibration import evaluation as ev
from searchguard.calibration import methods
from searchguard.esci.data import load_config, load_split
from searchguard.evaluation import bootstrap as bs
from searchguard.evaluation.grouped_cv import randomized_group_kfold
from searchguard.evaluation.metrics import LABELS, encode, expected_gain
from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS, resolve
from searchguard.run_baselines import run_info

OUT = REPORTS / "esci" / "calibration"
CAL_DIR = ARTIFACTS / "esci" / "calibration"
PRED = ARTIFACTS / "esci" / "predictions"
REGISTRY = REPORTS / "esci" / "run_registry.jsonl"
NAMES = {"tfidf_lr": "TF-IDF + LR", "bi_encoder": "Sentence embeddings + LR", "cross_encoder": "DistilBERT cross-encoder"}
METHODS = ["uncalibrated", "temperature", "vector"]
PCOLS = [f"p_{l}" for l in LABELS]


def load_preds(split: str, model: str, df: pd.DataFrame) -> np.ndarray:
    p = pd.read_parquet(PRED / split / f"{model}.parquet")
    d = df[["example_id"]].merge(p, on="example_id", how="left", validate="one_to_one")
    if d[PCOLS].isna().any().any():
        raise SystemExit(f"{model}: missing {split} predictions")
    probs = d[PCOLS].values.astype(float)
    return probs / probs.sum(1, keepdims=True)


def ensure_tfidf_calib(dcfg: dict):
    if (PRED / "calib" / "tfidf_lr.parquet").exists():
        return "present"
    from searchguard.run_baselines import TfidfLRModel

    C = json.load(open(REPORTS / "esci" / "selected_hyperparameters.json"))["tfidf_lr"]["C"]
    train, dev, calib = (load_split(dcfg, s) for s in ["train_fit", "dev", "calib"])
    m = TfidfLRModel(C, dcfg["subset"]["seed"]).fit(train)
    saved = pd.read_parquet(PRED / "dev" / "tfidf_lr.parquet")
    pdev = pd.DataFrame(m.proba(dev), columns=PCOLS).assign(example_id=dev.example_id.values)
    gap = float((pdev.merge(saved, on="example_id", suffixes=("", "_s"))[PCOLS].values -
                 pdev.merge(saved, on="example_id", suffixes=("", "_s"))[[c + "_s" for c in PCOLS]].values).__abs__().max())
    if gap > 1e-9:
        raise SystemExit(f"TF-IDF refit does not reproduce saved dev predictions (max gap {gap})")
    pc = m.proba(calib)
    pd.DataFrame({"example_id": calib.example_id.values, "pred": np.array(LABELS)[pc.argmax(1)],
                  "rank_score": expected_gain(pc, dcfg["evaluation"]["gains_primary"]),
                  **{c: pc[:, i] for i, c in enumerate(PCOLS)}}).to_parquet(PRED / "calib" / "tfidf_lr.parquet", index=False)
    return f"refit (C={C}); dev predictions reproduced, max gap {gap}"


# ----------------------------------------------------------------------------- stage 1: calib
def stage_calib(ccfg, dcfg):
    OUT.mkdir(parents=True, exist_ok=True)
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    tfidf_status = ensure_tfidf_calib(dcfg)
    calib = load_split(dcfg, "calib")
    y = encode(calib["esci_label"].values)
    folds = list(randomized_group_kfold(calib["query_id"].values, ccfg["calib_crossfit_folds"], ccfg["seed"]))
    res = {"tfidf_calib_predictions": tfidf_status, "calib_pairs": int(len(calib)),
           "calib_queries": int(calib.query_id.nunique()), "models": {}}
    for model in ccfg["models"]:
        probs = load_preds("calib", model, calib)
        res["models"][model] = {}
        for meth in METHODS:
            oof = np.zeros_like(probs)
            for tr, te in folds:
                oof[te] = methods.make(meth, ccfg).fit(probs[tr], y[tr]).transform(probs[te])
            full = methods.make(meth, ccfg).fit(probs, y)
            joblib.dump(full, CAL_DIR / f"{model}__{meth}.joblib")
            entry = {"crossfit": ev.summary(oof, calib["esci_label"].values, ccfg["ece_bins"]),
                     "params_full_calib": full.params()}
            if meth != "vector":
                entry["argmax_identical_to_uncalibrated"] = bool((oof.argmax(1) == probs.argmax(1)).all())
            res["models"][model][meth] = entry
        ts = methods.make("temperature", ccfg).fit(probs, y)
        res["models"][model]["review_threshold_temperature"] = ev.review_threshold(ts.transform(probs), ccfg["review"]["budget"])
    json.dump({**res, "run": run_info(dcfg)}, open(OUT / "calib_stage.json", "w"), indent=2)
    L = ["# Calibration, stage 1: calib split only (no test data)", "",
         f"Generated by `python -m searchguard.run_calibration --stage calib`. {res['calib_pairs']:,} pairs, "
         f"{res['calib_queries']} queries. Numbers are out-of-fold: each method is fitted on 4 query-grouped folds "
         f"of calib and scored on the 5th, so they are not flattered by fitting and scoring on the same pairs.", "",
         f"TF-IDF + LR calib predictions: {tfidf_status}.", "",
         "| Model | Method | Top-label ECE | Classwise ECE | Brier | Log loss | Accuracy | Macro F1 | Parameters (fit on all calib) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for model, mres in res["models"].items():
        for meth in METHODS:
            s, p = mres[meth]["crossfit"], mres[meth]["params_full_calib"]
            L.append(f"| {NAMES[model]} | {meth} | {s['ece_top_label']:.3f} | {s['ece_classwise']:.3f} | "
                     f"{s['brier_multiclass']:.3f} | {s['log_loss']:.3f} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | "
                     f"{json.dumps(p) if p else '-'} |")
    L += ["", "Temperature scaling leaves every prediction unchanged (checked out-of-fold for each model: "
          + ", ".join(f"{NAMES[m]}: {r['temperature']['argmax_identical_to_uncalibrated']}" for m, r in res["models"].items()) + ")."]
    (OUT / "calib_stage.md").write_text("\n".join(L) + "\n")
    print((OUT / "calib_stage.md").read_text())


# ----------------------------------------------------------------------------- stage 2: test
def plots(curves: dict, rel: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(rel), figsize=(4.2 * len(rel), 4.0), sharey=True)
    for ax, (model, d) in zip(np.atleast_1d(axes), rel.items()):
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="perfect calibration")
        for meth, color in [("uncalibrated", "#c0392b"), ("temperature", "#1f6fb2")]:
            conf, acc = d[meth]
            ax.plot(conf, acc, marker="o", ms=3.5, lw=1.5, color=color, label=meth)
        ax.set_title(NAMES[model], fontsize=10)
        ax.set_xlabel("Mean confidence in bin")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_ylabel("Accuracy in bin")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle("Reliability on the locked test split (15 equal-mass bins)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "reliability_test_locked.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for model, c in curves.items():
        ax.plot(c["coverage"], c["risk"], lw=1.6, label=NAMES[model])
    ax.set_xlabel("Coverage (share of pairs decided automatically)")
    ax.set_ylabel("Error rate among decided pairs")
    ax.set_title("Risk-coverage, temperature-scaled confidence (locked test)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage_test_locked.png", dpi=150)
    plt.close(fig)


def reliability_points(probs, y, n_bins):
    conf, hit = probs.max(1), (probs.argmax(1) == y).astype(float)
    b = ev.bin_index(conf, ev.equal_mass_edges(conf, n_bins))
    c = np.bincount(b, minlength=n_bins)
    ok = c > 0
    return ((np.bincount(b, conf, n_bins)[ok] / c[ok]).tolist(), (np.bincount(b, hit, n_bins)[ok] / c[ok]).tolist())


def stage_test(ccfg, dcfg, repeat_reason):
    info = run_info(dcfg)
    previous = [json.loads(l) for l in REGISTRY.read_text().splitlines()] if REGISTRY.exists() else []
    if any(r["kind"] == "final_eval_calibration" and r["data_fingerprint"] == info["data_fingerprint"] for r in previous) \
            and not repeat_reason:
        raise SystemExit("Calibration was already evaluated on test for this data; --repeat-reason is required (logged).")
    calib_stage = json.load(open(OUT / "calib_stage.json"))
    test = load_split(dcfg, "test", final_eval=True)
    y = encode(test["esci_label"].values)
    qindex = pd.Index(sorted(test.query_id.unique()))
    W = bs.query_weights(len(qindex), ccfg["bootstrap_resamples"], ccfg["seed"])
    B = ev.QueryBootstrap(test.query_id.values, W, qindex)
    nb, margin, costs = ccfg["ece_bins"], ccfg["non_inferiority_margin"], ccfg["costs"]

    res = {"test_pairs": int(len(test)), "test_queries": int(len(qindex)), "models": {}, "decisions": {}}
    rel, curves, cost_samples, cost_points = {}, {}, {}, {}
    for model in ccfg["models"]:
        raw = load_preds("test_locked", model, test)
        out, samp, rel[model] = {}, {}, {}
        for meth in METHODS:
            cal = joblib.load(CAL_DIR / f"{model}__{meth}.joblib")
            p = cal.transform(raw)
            s = ev.summary(p, test["esci_label"].values, nb)
            samp[meth] = {"ece": B.ece(p, y, nb), "brier": B.mean(ev.brier_rows(p, y)),
                          "log_loss": B.mean(ev.logloss_rows(p, y)),
                          "accuracy": B.mean((p.argmax(1) == y).astype(float)), "macro_f1": B.macro_f1(y, p.argmax(1))}
            out[meth] = {"point": s, "ci": {k: ev.ci(samp[meth][k], s[{'ece': 'ece_top_label', 'brier': 'brier_multiclass'}.get(k, k)])
                                            for k in samp[meth]},
                         "params": cal.params(), "aurc": ev.aurc(p, y)}
            if meth in ("uncalibrated", "temperature"):
                rel[model][meth] = reliability_points(p, y, nb)
            if meth == "temperature":
                out[meth]["argmax_identical_to_uncalibrated"] = bool((p.argmax(1) == raw.argmax(1)).all())
                curves[model] = ev.risk_coverage(p, y)
                tau = calib_stage["models"][model]["review_threshold_temperature"]
                review = p.max(1) < tau
                acc_mask = ~review
                acc_pred, acc_y = p.argmax(1)[acc_mask], y[acc_mask]
                errors = p.argmax(1) != y
                out["review_policy"] = {
                    "threshold_from_calib": round(tau, 4), "budget": ccfg["review"]["budget"],
                    "test_review_rate": round(float(review.mean()), 4),
                    "accepted_accuracy": round(float((acc_pred == acc_y).mean()), 4),
                    "accepted_macro_f1": round(ev.summary(p[acc_mask], test["esci_label"].values[acc_mask], nb)["macro_f1"], 4),
                    "all_pairs_accuracy": round(float((~errors).mean()), 4),
                    "share_of_errors_sent_to_review": round(float(errors[review].sum() / errors.sum()), 4)}
        for meth in ["temperature", "vector"]:
            out[meth]["minus_uncalibrated"] = {
                k: ev.diff(samp[meth][k], samp["uncalibrated"][k], out[meth]["ci"][k]["point"], out["uncalibrated"]["ci"][k]["point"])
                for k in samp[meth]}
        v = out["vector"]["minus_uncalibrated"]
        out["vector"]["non_inferiority"] = {
            k: {"lower_bound": v[k]["ci95"][0], "margin": margin, "preserved": bool(v[k]["ci95"][0] > margin)}
            for k in ["accuracy", "macro_f1"]}
        res["models"][model] = out

        # decision costs (illustrative relevance-level costs from the config)
        ts = joblib.load(CAL_DIR / f"{model}__temperature.joblib").transform(raw)
        tau = calib_stage["models"][model]["review_threshold_temperature"]
        variants = {"argmax (exclude if predicted I)": ev.decide(raw, costs, "argmax"),
                    "expected cost, uncalibrated": ev.decide(raw, costs, "expected_cost"),
                    "expected cost, temperature-scaled": ev.decide(ts, costs, "expected_cost"),
                    "expected cost, temperature-scaled + review": ev.decide(ts, costs, "expected_cost", ts.max(1) < tau)}
        for name, act in variants.items():
            rc = ev.realised_cost(act, y, costs, costs["review"])
            key = (model, name)
            cost_samples[key] = B.mean(rc) * 1000
            cost_points[key] = float(rc.mean() * 1000)
            res["decisions"].setdefault(model, {})[name] = {
                "cost_per_1000_pairs": ev.ci(cost_samples[key], cost_points[key]),
                "excluded_share": round(float((act == 1).mean()), 4), "review_share": round(float((act == 2).mean()), 4),
                "wrongly_excluded_E_or_S_per_1000": round(float(((act == 1) & np.isin(y, [0, 1])).mean() * 1000), 2)}
            if name.endswith("+ review"):
                res["decisions"][model][name]["cost_per_1000_review_sensitivity"] = {
                    str(r): round(float(ev.realised_cost(act, y, costs, r).mean() * 1000), 2) for r in costs["review_sensitivity"]}
    always_keep = ev.realised_cost(np.zeros(len(y), int), y, costs, costs["review"])
    res["decisions"]["reference: keep everything"] = {"cost_per_1000_pairs": ev.ci(B.mean(always_keep) * 1000, always_keep.mean() * 1000)}
    ck = ("cross_encoder", "expected cost, uncalibrated")
    res["decision_comparisons"] = {
        "DistilBERT: temperature-scaled minus uncalibrated (expected-cost rule)": ev.diff(
            cost_samples[("cross_encoder", "expected cost, temperature-scaled")], cost_samples[ck],
            cost_points[("cross_encoder", "expected cost, temperature-scaled")], cost_points[ck]),
        "DistilBERT uncalibrated minus TF-IDF + LR temperature-scaled (expected-cost rule)": ev.diff(
            cost_samples[ck], cost_samples[("tfidf_lr", "expected cost, temperature-scaled")],
            cost_points[ck], cost_points[("tfidf_lr", "expected cost, temperature-scaled")]),
        "DistilBERT temperature-scaled minus TF-IDF + LR temperature-scaled (expected-cost rule)": ev.diff(
            cost_samples[("cross_encoder", "expected cost, temperature-scaled")], cost_samples[("tfidf_lr", "expected cost, temperature-scaled")],
            cost_points[("cross_encoder", "expected cost, temperature-scaled")], cost_points[("tfidf_lr", "expected cost, temperature-scaled")]),
    }
    plots(curves, rel)
    res["run"] = info
    json.dump(res, open(OUT / "test_locked.json", "w"), indent=2, default=float)
    write_test_md(res, ccfg)
    with open(REGISTRY, "a") as f:
        f.write(json.dumps({"kind": "final_eval_calibration", **{k: info[k] for k in ["git_commit", "git_dirty", "data_fingerprint", "utc"]},
                            "repeat_reason": repeat_reason}) + "\n")
    print((OUT / "test_locked.md").read_text())


def fmt(c):
    return f"{c['point']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]"


def write_test_md(res, ccfg):
    L = ["# Calibration, stage 2: locked official test split (single evaluation)", "",
         f"Generated by `python -m searchguard.run_calibration --final-eval`. {res['test_pairs']:,} pairs, {res['test_queries']:,} queries. "
         "Calibrators were fitted on the calib split only and applied unchanged. 95% intervals: query-grouped paired bootstrap "
         f"({ccfg['bootstrap_resamples']} resamples); for ECE the 15 equal-mass bin edges are fixed from the full test predictions "
         "and kept for every resample.", "",
         "## Calibration quality", "",
         "| Model | Method | Top-label ECE [95% CI] | Classwise ECE | Brier [95% CI] | Log loss | Accuracy | Macro F1 |",
         "|---|---|---|---:|---|---:|---:|---:|"]
    for model, out in res["models"].items():
        for meth in METHODS:
            p, c = out[meth]["point"], out[meth]["ci"]
            L.append(f"| {NAMES[model]} | {meth} | {fmt(c['ece'])} | {p['ece_classwise']:.4f} | {fmt(c['brier'])} | "
                     f"{p['log_loss']:.4f} | {p['accuracy']:.4f} | {p['macro_f1']:.4f} |")
    L += ["", "## Change versus uncalibrated (paired)", "",
          "| Model | Method | ECE change [95% CI] | Brier change [95% CI] | Log-loss change [95% CI] | Accuracy change [95% CI] | Macro F1 change [95% CI] |",
          "|---|---|---|---|---|---|---|"]
    for model, out in res["models"].items():
        for meth in ["temperature", "vector"]:
            d = out[meth]["minus_uncalibrated"]
            L.append(f"| {NAMES[model]} | {meth} | " + " | ".join(
                f"{d[k]['point']:+.4f} [{d[k]['ci95'][0]:+.4f}, {d[k]['ci95'][1]:+.4f}]" for k in ["ece", "brier", "log_loss", "accuracy", "macro_f1"]) + " |")
    L += ["", "- Temperature scaling, predictions unchanged on test: " + ", ".join(
        f"{NAMES[m]}: {o['temperature']['argmax_identical_to_uncalibrated']}" for m, o in res["models"].items()) + ".",
          f"- Vector scaling, non-inferiority (paired 95% lower bound above {ccfg['non_inferiority_margin']}): " + "; ".join(
        f"{NAMES[m]}: accuracy {'preserved' if o['vector']['non_inferiority']['accuracy']['preserved'] else 'not shown'} "
        f"(lower bound {o['vector']['non_inferiority']['accuracy']['lower_bound']:+.4f}), macro F1 "
        f"{'preserved' if o['vector']['non_inferiority']['macro_f1']['preserved'] else 'not shown'} "
        f"(lower bound {o['vector']['non_inferiority']['macro_f1']['lower_bound']:+.4f})" for m, o in res["models"].items()) + ".",
          "", "![Reliability diagrams](reliability_test_locked.png)", "",
          "## Selective prediction and human review", "",
          f"Review threshold: the temperature-scaled confidence below which {ccfg['review']['budget']:.0%} of **calib** pairs fall, applied unchanged to test.", "",
          "| Model | AURC (lower is better) | Threshold | Test review rate | Accuracy, all pairs | Accuracy, auto-decided pairs | Macro F1, auto-decided | Share of all errors sent to review |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model, out in res["models"].items():
        r = out["review_policy"]
        L.append(f"| {NAMES[model]} | {out['temperature']['aurc']:.4f} | {r['threshold_from_calib']:.3f} | {r['test_review_rate']:.3f} | "
                 f"{r['all_pairs_accuracy']:.3f} | {r['accepted_accuracy']:.3f} | {r['accepted_macro_f1']:.3f} | {r['share_of_errors_sent_to_review']:.3f} |")
    L += ["", "![Risk-coverage](risk_coverage_test_locked.png)", "",
          "## Decision costs (illustrative, relevance level)", "",
          "Each pair is kept or excluded. Costs are fixed in `configs/calibration_v1.yaml` before any result: keeping an "
          "Irrelevant pair costs 1, a Complement 0.5; excluding an Exact pair costs 10, a Substitute 3, a Complement 1; one "
          f"review costs {ccfg['costs']['review']} and the reviewer is assumed to pick the cheaper action. These are cost points, "
          "not money; advertising outcomes are simulated in Phase 4.", "",
          "| Model | Policy | Cost per 1,000 pairs [95% CI] | Excluded | Reviewed | Exact/Substitute pairs wrongly excluded per 1,000 |",
          "|---|---|---|---:|---:|---:|"]
    for model, d in res["decisions"].items():
        if model.startswith("reference"):
            continue
        for name, r in d.items():
            L.append(f"| {NAMES[model]} | {name} | {r['cost_per_1000_pairs']['point']:.1f} [{r['cost_per_1000_pairs']['ci95'][0]:.1f}, "
                     f"{r['cost_per_1000_pairs']['ci95'][1]:.1f}] | {r['excluded_share']:.3f} | {r['review_share']:.3f} | "
                     f"{r['wrongly_excluded_E_or_S_per_1000']:.1f} |")
    k = res["decisions"]["reference: keep everything"]["cost_per_1000_pairs"]
    L += ["", f"Reference, keep every pair: {k['point']:.1f} [{k['ci95'][0]:.1f}, {k['ci95'][1]:.1f}] per 1,000 pairs.", "",
          "| Comparison | Cost difference per 1,000 pairs [95% CI] | CI excludes 0 |", "|---|---|---|"]
    for name, d in res["decision_comparisons"].items():
        L.append(f"| {name} | {d['point']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] | {'yes' if d['ci_excludes_0'] else 'no'} |")
    sens = {m: d["expected cost, temperature-scaled + review"]["cost_per_1000_review_sensitivity"] for m, d in res["decisions"].items()
            if not m.startswith("reference")}
    L += ["", "Review-cost sensitivity (temperature-scaled + review, cost per 1,000 pairs): " +
          "; ".join(f"{NAMES[m]}: " + ", ".join(f"review {r} -> {v}" for r, v in s.items()) for m, s in sens.items()) + "."]
    (OUT / "test_locked.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "calibration_v1.yaml"))
    ap.add_argument("--stage", choices=["calib"], default=None)
    ap.add_argument("--final-eval", action="store_true")
    ap.add_argument("--repeat-reason", default=None)
    a = ap.parse_args()
    ccfg = yaml.safe_load(open(a.config))
    dcfg = load_config(resolve(ccfg["data_config"]))
    if a.stage == "calib":
        stage_calib(ccfg, dcfg)
    elif a.final_eval:
        stage_test(ccfg, dcfg, a.repeat_reason)
    else:
        raise SystemExit("choose --stage calib or --final-eval")


if __name__ == "__main__":
    main()
