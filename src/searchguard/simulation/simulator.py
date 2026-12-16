"""Seeded advertising-event simulator (benchmark B2).

Each search term is one ESCI query-product pair. Its true relevance label sets the
*mean* of its click-through and conversion rates; each term then gets its own
lognormal deviation, so rates overlap heavily across classes (no label can be read
off a metric). Popularity is heavy-tailed, so most terms have few clicks, which is
what makes the statistics hard. Outcomes are generated per week:

    impressions ~ Poisson(popularity * seasonality)
    clicks      ~ Binomial(impressions, ctr)
    orders      ~ Binomial(clicks, cvr)
    spend       = clicks * cpc,  sales = orders * price,  contribution = margin * sales - spend

The world is split into what policies may see (`observed`) and what only the
evaluator may see (`truth`: true label, true rates, and every evaluation-week outcome).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from searchguard.evaluation.metrics import LABELS

OBSERVED_COLUMNS = ["term_id", "query_id", "impressions", "clicks", "orders", "spend", "sales",
                    "cpc", "price", "keyword_overlap", *[f"p_{l}" for l in LABELS], *[f"pcal_{l}" for l in LABELS]]


@dataclass
class World:
    observed: pd.DataFrame   # history aggregates + model outputs + catalog facts. Policies get ONLY this.
    truth: pd.DataFrame      # label, true rates, evaluation-period outcomes. Scoring only.


def simulate(terms: pd.DataFrame, scenario: dict, traffic: dict, n_hist: int, n_eval: int,
             rng: np.random.Generator) -> World:
    """terms: term_id, query_id, esci_label, keyword_overlap, p_* (uncalibrated), pcal_* (calibrated)."""
    n = len(terms)
    lab = terms["esci_label"].values
    base_ctr = np.array([scenario["ctr"][l] for l in lab])
    base_cvr = np.array([scenario["cvr"][l] for l in lab])
    ctr = np.clip(base_ctr * rng.lognormal(0, traffic["ctr_log_sd"], n), 0, 0.5)
    cvr = base_cvr * rng.lognormal(0, scenario["cvr_log_sd"], n)
    if scenario.get("informational_exact_share", 0) > 0:
        info = (lab == "E") & (rng.random(n) < scenario["informational_exact_share"])
        cvr = np.where(info, cvr * scenario["informational_multiplier"], cvr)
    cvr = np.clip(cvr, 0, 0.9)

    # competition per query: every term of a query shares its CPC level
    q_codes, q_idx = np.unique(terms["query_id"].values, return_inverse=True)
    cpc = traffic["cpc_median"] * rng.lognormal(0, traffic["cpc_query_log_sd"], len(q_codes))[q_idx]
    price = traffic["price_median"] * rng.lognormal(0, traffic["price_log_sd"], n)
    pop = traffic["impressions_median_per_week"] * rng.lognormal(0, traffic["impressions_log_sd"], n)
    phase = rng.uniform(0, 2 * np.pi)

    def weeks(start, count):
        t = np.arange(start, start + count)
        season = 1 + traffic["seasonality_amplitude"] * np.sin(2 * np.pi * t / 52 + phase)
        imp = rng.poisson(np.outer(pop, season))
        clk = rng.binomial(imp, ctr[:, None])
        ordr = rng.binomial(clk, cvr[:, None])
        return imp.sum(1), clk.sum(1), ordr.sum(1)

    hi, hc, ho = weeks(0, n_hist)
    ei, ec, eo = weeks(n_hist, n_eval)
    observed = pd.DataFrame({
        "term_id": terms["term_id"].values, "query_id": terms["query_id"].values,
        "impressions": hi, "clicks": hc, "orders": ho, "spend": hc * cpc, "sales": ho * price,
        "cpc": cpc, "price": price, "keyword_overlap": terms["keyword_overlap"].values,
        **{f"p_{l}": terms[f"p_{l}"].values for l in LABELS},
        **{f"pcal_{l}": terms[f"pcal_{l}"].values for l in LABELS},
    })
    assert list(observed.columns) == OBSERVED_COLUMNS
    eval_spend = ec * cpc
    eval_contrib = traffic["margin"] * eo * price - eval_spend
    exp_contrib_per_click = traffic["margin"] * cvr * price - cpc
    truth = pd.DataFrame({
        "term_id": terms["term_id"].values, "esci_label": lab, "true_ctr": ctr, "true_cvr": cvr,
        "eval_impressions": ei, "eval_clicks": ec, "eval_orders": eo,
        "eval_spend": eval_spend, "eval_contribution": eval_contrib,
        "expected_contribution_per_click": exp_contrib_per_click,
        "valuable": exp_contrib_per_click > 0,   # keeping it is worth money on average
    })
    return World(observed=observed, truth=truth)
