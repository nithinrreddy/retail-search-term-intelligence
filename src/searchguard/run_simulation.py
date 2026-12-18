"""Phase 4: compare search-term decision policies in the seeded advertising simulator.

    python -m searchguard.run_simulation

Writes reports/simulation/policy_comparison.{json,md}. All money is SIMULATED.
Search terms = dev-split query-product pairs; relevance probabilities = DistilBERT
cross-encoder dev predictions (uncalibrated, and temperature-scaled with the
calibrator fitted on calib). Policies see only history weeks + model outputs;
scoring uses only the later evaluation weeks and the simulator's hidden truth.
"""

from __future__ import annotations

import copy
import json
import time

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from searchguard.esci.data import load_config, load_split
from searchguard.evaluation.grouped_cv import randomized_group_kfold
from searchguard.evaluation.metrics import LABELS, classification_metrics
from searchguard.models import lexical
from searchguard.models.tfidf_lr import short_product
from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS, resolve
from searchguard.run_baselines import run_info
from searchguard.simulation import policies as pol
from searchguard.simulation.simulator import simulate

OUT = REPORTS / "simulation"


def build_terms(scfg) -> pd.DataFrame:
    dcfg = load_config(resolve(scfg["data_config"]))
    df = load_split(dcfg, scfg["pairs_from"])
    p = pd.read_parquet(ARTIFACTS / "esci" / "predictions" / scfg["pairs_from"] / "cross_encoder.parquet")
    df = df.merge(p, on="example_id", how="left", validate="one_to_one")
    raw = df[[f"p_{l}" for l in LABELS]].values
    raw = raw / raw.sum(1, keepdims=True)
    ts = joblib.load(ARTIFACTS / "esci" / "calibration" / "cross_encoder__temperature.joblib")
    cal = ts.transform(raw)
    return pd.DataFrame({"term_id": df["example_id"].values, "query_id": df["query_id"].values,
                         "esci_label": df["esci_label"].values,
                         "keyword_overlap": lexical.keyword_overlap(df["query"].tolist(), short_product(df)),
                         **{f"p_{l}": raw[:, i] for i, l in enumerate(LABELS)},
                         **{f"pcal_{l}": cal[:, i] for i, l in enumerate(LABELS)}})


def score(world, act, review_cost):
    t = world.truth
    retained = (act == pol.KEEP) | ((act == pol.REVIEW) & t["valuable"].values)  # reviewer keeps valuable terms
    excluded_auto = act == pol.EXCLUDE
    wrong = excluded_auto & t["valuable"].values
    return {
        "net_utility": float(t["eval_contribution"].values[retained].sum() - review_cost * (act == pol.REVIEW).sum()),
        "spend_removed": float(t["eval_spend"].values[~retained].sum()),
        "auto_excluded_terms": int(excluded_auto.sum()),
        "wrongly_excluded_valuable_terms": int(wrong.sum()),
        "contribution_lost_to_wrong_exclusions": float(t["eval_contribution"].values[wrong].sum()),
        "auto_excluded_exact_or_substitute": int((excluded_auto & np.isin(t["esci_label"].values, ["E", "S"])).sum()),
        "reviewed_terms": int((act == pol.REVIEW).sum()),
        # added 2026-12-17 (protocol change log): money spent on kept terms that lose money, sales lost by
        # wrongly blocking profitable terms, and the share of blocks that hit a profitable term
        "wasted_spend": float(t["eval_spend"].values[retained & ~t["valuable"].values].sum()),
        "missed_profitable_orders": float(t["eval_orders"].values[wrong].sum()),
        "incorrect_block_rate": float(wrong.sum() / excluded_auto.sum()) if excluded_auto.sum() else float("nan"),
    }


def leakage_checks(terms, scen, traffic, scfg, rng) -> dict:
    """Run on one simulated world per scenario (protocol §9)."""
    w = simulate(terms, scen, traffic, scfg["history_periods"], scfg["eval_periods"], rng)
    o, t = w.observed, w.truth
    clicked = o["clicks"].values > 0
    ctr = np.where(o["impressions"] > 0, o["clicks"] / o["impressions"].clip(lower=1), np.nan)
    cvr = np.where(clicked, o["orders"] / o["clicks"].clip(lower=1), np.nan)
    feats = np.column_stack([np.log1p(o["impressions"]), np.nan_to_num(ctr, nan=-1), np.nan_to_num(cvr, nan=-1),
                             np.isnan(cvr).astype(float), np.log(o["cpc"])])
    truth_feats = np.column_stack([np.log(t["true_ctr"]), np.log(np.clip(t["true_cvr"], 1e-6, 1))])
    y = t["esci_label"].values

    def cv_f1(X):
        pred = np.empty(len(y), dtype=object)
        for tr, te in randomized_group_kfold(o["query_id"].values, 5, seed=0):
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            pred[te] = m.predict(sc.transform(X[te]))
        return round(classification_metrics(y, pred)["macro_f1"], 4)

    # deterministic-leakage check: share of clicked terms whose observed CTR falls in a single-label bin
    s = pd.DataFrame({"ctr": ctr[clicked], "y": y[clicked]})
    s["bin"] = pd.qcut(s["ctr"].rank(method="first"), 50, labels=False)
    pure = s.groupby("bin")["y"].nunique()
    return {
        "metrics_only_classifier_macro_f1": cv_f1(feats),
        "true_rates_classifier_macro_f1_(separability_put_in_by_assumption)": cv_f1(truth_feats),
        "majority_class_macro_f1_reference": round(classification_metrics(y, np.full(len(y), pd.Series(y).mode()[0]))["macro_f1"], 4),
        "share_of_clicked_terms_in_single_label_ctr_bins": round(float(s["bin"].isin(pure[pure == 1].index).mean()), 4),
        "terms_with_zero_clicks_in_history": round(float((~clicked).mean()), 4),
        "valuable_share_by_label": t.groupby("esci_label")["valuable"].mean().round(3).to_dict(),
    }


def run_scenarios(terms, scfg, pc, trials, scen_overrides=None, traffic_overrides=None, review_cost=None):
    traffic = {**scfg["traffic"], **(traffic_overrides or {})}
    review_cost = pc["review_cost_usd"] if review_cost is None else review_cost
    out = {}
    for si, (sname, scen) in enumerate(scfg["scenarios"].items()):
        scen = {**scen, **(scen_overrides or {}).get(sname, {})}
        rows, reasons = [], {}
        for tr in range(trials):
            rng = np.random.default_rng([scfg["seed"], si, tr])
            w = simulate(terms, scen, traffic, scfg["history_periods"], scfg["eval_periods"], rng)
            for pname, f in pol.POLICIES.items():
                act, reason = f(w.observed, pc, traffic["margin"])
                rows.append({"trial": tr, "policy": pname, **score(w, act, review_cost)})
                if tr == 0:
                    reasons[pname] = pd.Series(reason).value_counts().to_dict()
            oracle = np.where(w.truth["valuable"].values, pol.KEEP, pol.EXCLUDE)
            rows.append({"trial": tr, "policy": "Oracle (knows true value; reference only)", **score(w, oracle, 0.0)})
            if tr == 0:
                reasons["growth_candidates_trial0"] = int(pol.growth_candidates(w.observed, pc, traffic["margin"]).sum())
        out[sname] = {"rows": pd.DataFrame(rows), "reason_codes_trial0": reasons}
    return out


def interval(x):
    return [round(float(np.percentile(x, 2.5)), 1), round(float(np.percentile(x, 97.5)), 1)]


ABS_METRICS = ["net_utility", "wasted_spend", "missed_profitable_orders", "incorrect_block_rate",
               "auto_excluded_terms", "wrongly_excluded_valuable_terms", "reviewed_terms"]


def absolute(x: pd.Series) -> dict:
    """Mean and middle 95% over simulated worlds (worlds where the metric is undefined, e.g. no blocks, are skipped)."""
    x = x.dropna()
    if x.empty:
        return {"mean": None, "ci95_over_trials": None, "worlds": 0}
    return {"mean": round(float(x.mean()), 4), "ci95_over_trials": [round(float(np.percentile(x, 2.5)), 4),
                                                                    round(float(np.percentile(x, 97.5)), 4)],
            "worlds": int(len(x))}


def summarise(res):
    summ = {}
    for sname, r in res.items():
        df = r["rows"]
        piv = df.pivot(index="trial", columns="policy", values="net_utility")
        base, fixed = piv["No exclusion"], piv["Fixed-threshold ML (uncalibrated P(I) >= 0.5)"]
        rel = piv["Calibrated cost-sensitive (Bayesian CVR)"] - piv["Bayesian CVR, pooled prior (no relevance model)"]
        rv = piv["Risk-aware + human review"] - piv["Calibrated cost-sensitive (Bayesian CVR)"]
        s = {}
        for p in df["policy"].unique():
            g = df[df.policy == p]
            s[p] = {"net_utility_mean": round(float(g.net_utility.mean()), 1),
                    "minus_no_exclusion": {"mean": round(float((piv[p] - base).mean()), 1), "ci95_over_trials": interval(piv[p] - base),
                                           "share_of_trials_better": round(float((piv[p] > base).mean()), 3)},
                    "minus_fixed_threshold_ml": {"mean": round(float((piv[p] - fixed).mean()), 1), "ci95_over_trials": interval(piv[p] - fixed)},
                    "absolute": {k: absolute(g[k]) for k in ABS_METRICS},
                    **{k: round(float(g[k].mean()), 1) for k in ["spend_removed", "auto_excluded_terms", "wrongly_excluded_valuable_terms",
                                                                 "contribution_lost_to_wrong_exclusions",
                                                                 "auto_excluded_exact_or_substitute", "reviewed_terms"]}}
        summ[sname] = {"policies": s, "reason_codes_trial0": r["reason_codes_trial0"],
                       "relevance_prior_minus_pooled_prior": {"mean": round(float(rel.mean()), 1), "ci95_over_trials": interval(rel),
                                                              "share_of_trials_better": round(float((rel > 0).mean()), 3)},
                       "risk_aware_minus_calibrated_cost_sensitive": {"mean": round(float(rv.mean()), 1), "ci95_over_trials": interval(rv),
                                                                      "share_of_trials_better": round(float((rv > 0).mean()), 3)}}
    return summ


def main():
    t0 = time.time()
    scfg = yaml.safe_load(open(CONFIGS / "simulation_v1.yaml"))
    pc = scfg["policies"]
    dcfg = load_config(resolve(scfg["data_config"]))
    OUT.mkdir(parents=True, exist_ok=True)
    terms = build_terms(scfg)
    print(f"{len(terms):,} search terms from {scfg['pairs_from']} pairs")

    checks = {s: leakage_checks(terms, sc, scfg["traffic"], scfg, np.random.default_rng([scfg["seed"], 99, i]))
              for i, (s, sc) in enumerate(scfg["scenarios"].items())}
    main_res = summarise(run_scenarios(terms, scfg, pc, scfg["trials"]))
    print(f"main runs done in {time.time() - t0:.0f}s")

    sens = {}
    S, n = scfg["sensitivity"], scfg["sensitivity"]["trials"]
    variants = [(f"prior strength {v}", dict(pc=dict(pc, prior_strength_clicks=v))) for v in S["prior_strength_clicks"]] + \
               [(f"CVR noise x{m}", dict(scen={s: {"cvr_log_sd": sc["cvr_log_sd"] * m} for s, sc in scfg["scenarios"].items()}))
                for m in S["cvr_log_sd_multiplier"]] + \
               [(f"popularity median {v}/week", dict(traffic={"impressions_median_per_week": v})) for v in S["impressions_median_per_week"]] + \
               [(f"review cost ${v}", dict(review=v)) for v in S["review_cost_usd"]] + \
               [(f"price median ${v}", dict(traffic={"price_median": v})) for v in S["price_median"]]
    for name, v in variants:
        r = summarise(run_scenarios(terms, scfg, v.get("pc", pc), n, v.get("scen"), v.get("traffic"), v.get("review")))
        sens[name] = {s: {p: r[s]["policies"][p]["minus_no_exclusion"]["mean"] for p in
                          ["Calibrated cost-sensitive (Bayesian CVR)", "Bayesian CVR, pooled prior (no relevance model)",
                           "Risk-aware + human review", "Performance rule (>= 10 clicks, 0 orders)",
                           "Fixed-threshold ML (uncalibrated P(I) >= 0.5)", "Keyword-based exclusion"]} for s in r}

    # Threshold sensitivity (added 2026-12-17): one threshold at a time, 50 worlds, same worlds as the baseline row.
    THR = {"baseline (config values)": {},
           **{f"min clicks {v}": {"min_clicks_for_evidence": v} for v in S["min_clicks_for_evidence"]},
           **{f"protect if P(E)+P(S) >= {v}": {"protect_if_p_exact_or_substitute_above": v} for v in S["protect_threshold"]},
           **{f"block if P(loss) > {v}": {"exclude_if_p_unprofitable_above": v} for v in S["exclude_threshold"]},
           **{f"review if P(loss) > {v}": {"review_if_p_unprofitable_above": v} for v in S["review_threshold"]},
           **{f"prior strength {v} clicks": {"prior_strength_clicks": v} for v in S["prior_strength_clicks"]}}
    KEY = ["Risk-aware + human review", "Calibrated cost-sensitive (Bayesian CVR)", "Bayesian CVR, pooled prior (no relevance model)"]
    thr = {}
    for name, over in THR.items():
        r = summarise(run_scenarios(terms, scfg, dict(pc, **over), n))
        thr[name] = {s: {p: {"minus_no_exclusion": r[s]["policies"][p]["minus_no_exclusion"]["mean"],
                             "ci95": r[s]["policies"][p]["minus_no_exclusion"]["ci95_over_trials"],
                             "wrongly_excluded_valuable_terms": r[s]["policies"][p]["wrongly_excluded_valuable_terms"],
                             "reviewed_terms": r[s]["policies"][p]["reviewed_terms"],
                             "wasted_spend": r[s]["policies"][p]["absolute"]["wasted_spend"]["mean"]} for p in KEY} for s in r}
    print(f"threshold sensitivity done in {time.time() - t0:.0f}s")

    res = {"terms": int(len(terms)), "config": scfg, "leakage_and_realism_checks": checks, "results": main_res,
           "sensitivity_mean_net_utility_minus_no_exclusion": sens, "threshold_sensitivity": thr, "runtime_seconds": round(time.time() - t0, 1),
           "run": run_info(dcfg)}
    json.dump(res, open(OUT / "policy_comparison.json", "w"), indent=2, default=str)
    write_md(res)
    print((OUT / "policy_comparison.md").read_text())


def write_md(res):
    c = res["config"]
    L = ["# Search-term decision policies in the advertising simulator (SIMULATED)", "",
         f"Generated by `python -m searchguard.run_simulation` in {res['runtime_seconds']:.0f} s. **Every dollar figure below is simulated** "
         "from the assumptions in `configs/simulation_v1.yaml`; nothing here measures real advertising savings.", "",
         f"Search terms: {res['terms']:,} ESCI dev-split query-product pairs. Relevance probabilities: DistilBERT cross-encoder "
         "(uncalibrated for the fixed-threshold policy; temperature-scaled with the calib-fitted calibrator for the Bayesian policies). "
         f"Policies observe {c['history_periods']} weeks; decisions are scored on the next {c['eval_periods']} weeks, which no policy sees. "
         f"{c['trials']} independent simulated worlds per scenario; all policies face the same worlds (paired). "
         "Intervals are the middle 95% of the paired per-world differences.", "",
         "## Leakage and realism checks (one world per scenario)", "",
         "| Scenario | Metrics-only classifier macro F1 | Classifier on the TRUE rates (separability assumed) | Majority-class macro F1 | Clicked terms in single-label CTR bins | Terms with 0 history clicks |",
         "|---|---:|---:|---:|---:|---:|"]
    for s, ch in res["leakage_and_realism_checks"].items():
        L.append(f"| {s} | {ch['metrics_only_classifier_macro_f1']:.3f} | {ch['true_rates_classifier_macro_f1_(separability_put_in_by_assumption)']:.3f} | "
                 f"{ch['majority_class_macro_f1_reference']:.3f} | {ch['share_of_clicked_terms_in_single_label_ctr_bins']:.3f} | "
                 f"{ch['terms_with_zero_clicks_in_history']:.3f} |")
    L += ["", "Share of terms that are truly worth keeping (expected contribution per click > 0), by relevance label:", ""]
    for s, ch in res["leakage_and_realism_checks"].items():
        L.append(f"- {s}: " + ", ".join(f"{k} {v:.0%}" for k, v in ch["valuable_share_by_label"].items()))
    for s, r in res["results"].items():
        L += ["", f"## Scenario: {s}", "",
              "| Policy | Net utility, mean (sim. $) | Minus no exclusion [95% of worlds] | Worlds better than no exclusion | Minus fixed-threshold ML [95%] | Spend removed | Auto-excluded terms | Wrongly excluded valuable terms | Contribution lost to them | Auto-excluded Exact/Substitute | Reviews |",
              "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for p, v in r["policies"].items():
            a, b = v["minus_no_exclusion"], v["minus_fixed_threshold_ml"]
            L.append(f"| {p} | {v['net_utility_mean']:,.0f} | {a['mean']:+,.0f} [{a['ci95_over_trials'][0]:+,.0f}, {a['ci95_over_trials'][1]:+,.0f}] | "
                     f"{a['share_of_trials_better']:.0%} | {b['mean']:+,.0f} [{b['ci95_over_trials'][0]:+,.0f}, {b['ci95_over_trials'][1]:+,.0f}] | "
                     f"{v['spend_removed']:,.0f} | {v['auto_excluded_terms']:,.0f} | {v['wrongly_excluded_valuable_terms']:,.0f} | "
                     f"{v['contribution_lost_to_wrong_exclusions']:,.0f} | {v['auto_excluded_exact_or_substitute']:,.0f} | {v['reviewed_terms']:,.0f} |")
        for key, label in [("relevance_prior_minus_pooled_prior", "What the relevance model adds (relevance-informed prior minus pooled prior)"),
                           ("risk_aware_minus_calibrated_cost_sensitive", "Risk-aware + review minus calibrated cost-sensitive")]:
            d = r[key]
            L += ["", f"{label}: {d['mean']:+,.0f} [{d['ci95_over_trials'][0]:+,.0f}, {d['ci95_over_trials'][1]:+,.0f}], better in {d['share_of_trials_better']:.0%} of worlds."]
        rc = r["reason_codes_trial0"].get("Risk-aware + human review", {})
        L += ["", "Reason codes, risk-aware policy, first world: " + ", ".join(f"`{k}` {v:,}" for k, v in rc.items()) +
              f". Growth candidates (confidently profitable): {r['reason_codes_trial0']['growth_candidates_trial0']:,}."]
    FAM = [("1. Never block", "No exclusion"), ("2. Relevance only: keyword overlap", "Keyword-based exclusion"),
           ("2. Relevance only: uncalibrated model", "Fixed-threshold ML (uncalibrated P(I) >= 0.5)"),
           ("2. Relevance only: calibrated model", "Relevance-only (calibrated P(I) >= 0.5)"),
           ("3. Financial only: 10 clicks, 0 orders", "Performance rule (>= 10 clicks, 0 orders)"),
           ("3. Financial only: Bayesian, pooled prior", "Bayesian CVR, pooled prior (no relevance model)"),
           ("4. Combined: Bayesian + relevance prior", "Calibrated cost-sensitive (Bayesian CVR)"),
           ("4. Combined: SearchGuard (risk-aware + review)", "Risk-aware + human review"),
           ("Reference: oracle (knows hidden value)", "Oracle (knows true value; reference only)")]
    def ab(a, k, d=0, pct=False):
        x = a[k]
        if x["mean"] is None:
            return "n/a (no blocks)"
        f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:,.{d}f}")
        return f"{f(x['mean'])} [{f(x['ci95_over_trials'][0])}, {f(x['ci95_over_trials'][1])}]"
    for s, rr in res["results"].items():
        L += ["", f"## Policy families, scenario {s}: requested metrics (mean [middle 95% of worlds])", "",
              "| Policy | Simulated profit | Wasted spend (kept losing terms) | Profitable sales missed | Share of blocks that were profitable | Blocks | Reviews |",
              "|---|---|---|---|---|---:|---:|"]
        for label, key in FAM:
            a = rr["policies"][key]["absolute"]
            L.append(f"| {label} | {ab(a, 'net_utility')} | {ab(a, 'wasted_spend')} | {ab(a, 'missed_profitable_orders', 1)} | "
                     f"{ab(a, 'incorrect_block_rate', pct=True)} | {a['auto_excluded_terms']['mean']:,.0f} | {a['reviewed_terms']['mean']:,.0f} |")
    L += ["", "Reading this table: *wasted spend* is money spent in the scoring weeks on kept terms whose true expected contribution is negative. "
              "*Profitable sales missed* counts orders, in the scoring weeks, from profitable terms that a policy blocked automatically. "
              "*Share of blocks that were profitable* is the incorrect-blocking rate; compare it with the number of blocks (a policy can have a "
              "low rate and still block many good terms, or the reverse). Absolute intervals overlap because the simulated worlds differ "
              "in size (traffic, prices); to compare two policies use the paired differences in the scenario tables above, where both "
              "policies face the same worlds.",
          "", "**Assumption that flatters the review policy:** the simulated reviewer always knows whether a term is truly profitable. "
              "Real reviewers make mistakes, so the review policy's wasted-spend and missed-sales figures are best cases. Each review costs "
              f"${c['policies']['review_cost_usd']:.2f}, and at most {c['policies']['review_budget_share']:.0%} of terms can be reviewed; "
              "the budget is almost always fully used."]
    T = res["threshold_sensitivity"]
    L += ["", "## Threshold sensitivity (one threshold changed at a time, 50 worlds, simulated $)", "",
          "Each cell: profit minus never-block [middle 95% of worlds] · profitable terms wrongly blocked · reviews. "
          "The baseline row uses the same 50 worlds with the configured thresholds.", ""]
    for p in ["Risk-aware + human review", "Calibrated cost-sensitive (Bayesian CVR)"]:
        L += [f"**{p}**", "", "| Setting | " + " | ".join(T["baseline (config values)"].keys()) + " |", "|---|" + "---|" * len(T["baseline (config values)"])]
        for name, d in T.items():
            cells = []
            for s in d:
                v = d[s][p]
                cells.append(f"{v['minus_no_exclusion']:+,.0f} [{v['ci95'][0]:+,.0f}, {v['ci95'][1]:+,.0f}] · {v['wrongly_excluded_valuable_terms']:.1f} · {v['reviewed_terms']:.0f}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["", "## Sensitivity (mean net utility minus no exclusion, simulated $, 50 worlds each)", "",
          "| Assumption changed | Scenario | Calibrated cost-sensitive | Same, pooled prior | Risk-aware + review | Performance rule | Fixed-threshold ML | Keyword |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, d in res["sensitivity_mean_net_utility_minus_no_exclusion"].items():
        for s, v in d.items():
            L.append(f"| {name} | {s} | {v['Calibrated cost-sensitive (Bayesian CVR)']:+,.0f} | {v['Bayesian CVR, pooled prior (no relevance model)']:+,.0f} | "
                     f"{v['Risk-aware + human review']:+,.0f} | {v['Performance rule (>= 10 clicks, 0 orders)']:+,.0f} | "
                     f"{v['Fixed-threshold ML (uncalibrated P(I) >= 0.5)']:+,.0f} | {v['Keyword-based exclusion']:+,.0f} |")
    L += ["", "## Scope of a recommendation", "",
          "An exclusion here means an **exact-match negative keyword for that query on that product's ad**. "
          "None of these policies proposes phrase- or broad-match negatives, which would block many other queries and need separate evidence. "
          "Competitor-brand and Substitute terms are never auto-excluded by the risk-aware policy; it routes them to review."]
    (OUT / "policy_comparison.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
