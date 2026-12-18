"""Search-term decision policies. Every policy receives ONLY `World.observed`.

Actions: keep, exclude (exact-match negative keyword for this query on this product;
never a broader phrase or broad-match rule), review (a human decides).
Every decision carries a reason code, so it can be audited.

Bayesian conversion rate (policies 4 and 5)
- Empirical-Bayes prior mean per term from its calibrated relevance probabilities:
  mu_i = sum_k pcal_ik * m_k, where m_k (CVR per relevance class) is estimated from
  history across all terms by non-negative least squares of orders on clicks x pcal.
  It uses model probabilities and observed outcomes only, never true labels.
- Beta(kappa * mu_i + orders_i, kappa * (1 - mu_i) + clicks_i - orders_i) posterior.
- A term is unprofitable per click if CVR < cpc / (margin * price) (the break-even CVR).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import beta

from searchguard.evaluation.metrics import LABELS
from searchguard.simulation.simulator import OBSERVED_COLUMNS

KEEP, EXCLUDE, REVIEW = 0, 1, 2


def _check(obs: pd.DataFrame):
    extra = set(obs.columns) - set(OBSERVED_COLUMNS)
    if extra:
        raise ValueError(f"policy received columns it must not see: {sorted(extra)}")


def class_cvr_estimates(obs: pd.DataFrame) -> np.ndarray:
    P = obs[[f"pcal_{l}" for l in LABELS]].values
    w = obs["clicks"].values.astype(float)
    A = P * w[:, None]
    m, _ = nnls(A, obs["orders"].values.astype(float))
    return np.clip(m, 1e-4, 0.9)


def posterior_p_unprofitable(obs: pd.DataFrame, kappa: float, margin: float, use_relevance: bool = True):
    if use_relevance:
        P = obs[[f"pcal_{l}" for l in LABELS]].values
        mu = np.clip(P @ class_cvr_estimates(obs), 1e-4, 0.9)
    else:  # ablation: one pooled prior mean for every term, no relevance model
        mu = np.full(len(obs), np.clip(obs["orders"].sum() / max(obs["clicks"].sum(), 1), 1e-4, 0.9))
    a = kappa * mu + obs["orders"].values
    b = kappa * (1 - mu) + obs["clicks"].values - obs["orders"].values
    breakeven = np.clip(obs["cpc"].values / (margin * obs["price"].values), 0, 1)
    return beta.cdf(breakeven, a, b), mu


def no_exclusion(obs, pc, margin):
    _check(obs)
    return np.full(len(obs), KEEP), np.array(["keep:no_exclusion_policy"] * len(obs), dtype=object)


def keyword(obs, pc, margin):
    _check(obs)
    ex = obs["keyword_overlap"].values < pc["keyword_overlap_threshold"]
    return np.where(ex, EXCLUDE, KEEP), np.where(ex, "exclude:low_keyword_overlap", "keep:keyword_overlap_ok").astype(object)


def fixed_threshold_ml(obs, pc, margin):
    _check(obs)
    ex = obs["p_I"].values >= pc["fixed_threshold_p_irrelevant"]
    return np.where(ex, EXCLUDE, KEEP), np.where(ex, "exclude:uncalibrated_p_irrelevant_high", "keep:p_irrelevant_low").astype(object)


def relevance_only_calibrated(obs, pc, margin):
    """Relevance-only baseline on calibrated probabilities: exclude when calibrated P(I) >= the same 0.5 cut-off."""
    _check(obs)
    ex = obs["pcal_I"].values >= pc["fixed_threshold_p_irrelevant"]
    return np.where(ex, EXCLUDE, KEEP), np.where(ex, "exclude:calibrated_p_irrelevant_high", "keep:p_irrelevant_low").astype(object)


def performance_rule(obs, pc, margin):
    """Conventional practitioner heuristic, no model: exclude after N clicks with zero orders."""
    _check(obs)
    ex = (obs["clicks"].values >= pc["performance_rule_min_clicks"]) & (obs["orders"].values == 0)
    return np.where(ex, EXCLUDE, KEEP), np.where(ex, "exclude:clicks_without_orders", "keep:rule_not_triggered").astype(object)


def bayesian_pooled_prior(obs, pc, margin):
    """Ablation of policy 4: same Bayesian rule, but the prior ignores the relevance model."""
    return calibrated_cost_sensitive(obs, pc, margin, use_relevance=False)


def calibrated_cost_sensitive(obs, pc, margin, use_relevance=True):
    _check(obs)
    p_unprof, _ = posterior_p_unprofitable(obs, pc["prior_strength_clicks"], margin, use_relevance)
    enough = obs["clicks"].values >= pc["min_clicks_for_evidence"]
    ex = enough & (p_unprof > pc["exclude_if_p_unprofitable_above"])
    reason = np.where(ex, "exclude:posterior_unprofitable",
                      np.where(enough, "keep:not_confidently_unprofitable", "keep:insufficient_evidence"))
    return np.where(ex, EXCLUDE, KEEP), reason.astype(object)


def risk_aware_with_review(obs, pc, margin):
    _check(obs)
    p_unprof, _ = posterior_p_unprofitable(obs, pc["prior_strength_clicks"], margin)
    enough = obs["clicks"].values >= pc["min_clicks_for_evidence"]
    p_es = obs["pcal_E"].values + obs["pcal_S"].values
    protected = p_es >= pc["protect_if_p_exact_or_substitute_above"]
    strong = enough & (p_unprof > pc["exclude_if_p_unprofitable_above"])
    middling = enough & (p_unprof > pc["review_if_p_unprofitable_above"]) & ~strong
    act = np.where(strong & ~protected, EXCLUDE, KEEP)
    candidates = (strong & protected) | middling
    # review budget: highest-spend candidates first
    budget = int(np.floor(pc["review_budget_share"] * len(obs)))
    order = np.argsort(-np.where(candidates, obs["spend"].values, -np.inf), kind="stable")
    chosen = np.zeros(len(obs), bool)
    chosen[order[:budget]] = True
    chosen &= candidates
    act = np.where(chosen, REVIEW, act)
    reason = np.select(
        [chosen & strong & protected, chosen & middling, act == EXCLUDE,
         candidates & ~chosen, ~enough],
        ["review:likely_relevant_but_unprofitable", "review:uncertain_profitability", "exclude:posterior_unprofitable",
         "keep:review_budget_exhausted", "keep:insufficient_evidence"],
        default="keep:not_confidently_unprofitable")
    return act, reason.astype(object)


POLICIES = {
    "No exclusion": no_exclusion,
    "Keyword-based exclusion": keyword,
    "Fixed-threshold ML (uncalibrated P(I) >= 0.5)": fixed_threshold_ml,
    "Relevance-only (calibrated P(I) >= 0.5)": relevance_only_calibrated,
    "Performance rule (>= 10 clicks, 0 orders)": performance_rule,
    "Bayesian CVR, pooled prior (no relevance model)": bayesian_pooled_prior,
    "Calibrated cost-sensitive (Bayesian CVR)": calibrated_cost_sensitive,
    "Risk-aware + human review": risk_aware_with_review,
}


def growth_candidates(obs, pc, margin) -> np.ndarray:
    """Terms confidently profitable: a recommendation to consider more budget (reported, not scored)."""
    p_unprof, _ = posterior_p_unprofitable(obs, pc["prior_strength_clicks"], margin)
    return (obs["clicks"].values >= pc["min_clicks_for_evidence"]) & (1 - p_unprof > pc["growth_if_p_profitable_above"])
