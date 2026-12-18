import numpy as np
import pandas as pd
import pytest
import yaml

from searchguard.paths import CONFIGS
from searchguard.simulation import policies as pol
from searchguard.simulation.simulator import OBSERVED_COLUMNS, simulate

LABS = ["E", "S", "C", "I"]


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(CONFIGS / "simulation_v1.yaml"))


def toy_terms(n=400, seed=0):
    r = np.random.default_rng(seed)
    y = r.choice(LABS, n, p=[0.6, 0.2, 0.05, 0.15])
    P = r.dirichlet(np.ones(4), n)
    d = {"term_id": np.arange(n), "query_id": np.arange(n) // 8, "esci_label": y, "keyword_overlap": r.random(n)}
    for i, l in enumerate(LABS):
        d[f"p_{l}"] = P[:, i]
        d[f"pcal_{l}"] = P[:, i]
    return pd.DataFrame(d)


def world(cfg, scen="aligned", seed=1):
    return simulate(toy_terms(), cfg["scenarios"][scen], cfg["traffic"], cfg["history_periods"], cfg["eval_periods"],
                    np.random.default_rng(seed))


def test_policies_see_only_observed_columns(cfg):
    w = world(cfg)
    assert list(w.observed.columns) == OBSERVED_COLUMNS
    hidden = {"esci_label", "true_ctr", "true_cvr", "valuable", "eval_contribution", "eval_spend"}
    assert not hidden & set(w.observed.columns)
    leaky = w.observed.assign(esci_label=w.truth["esci_label"].values)
    for f in pol.POLICIES.values():
        with pytest.raises(ValueError):
            f(leaky, cfg["policies"], cfg["traffic"]["margin"])


def test_simulation_is_seeded(cfg):
    a, b = world(cfg, seed=5), world(cfg, seed=5)
    pd.testing.assert_frame_equal(a.observed, b.observed)
    assert not world(cfg, seed=6).observed["clicks"].equals(a.observed["clicks"])


def test_counts_are_consistent(cfg):
    o = world(cfg).observed
    assert (o["clicks"] <= o["impressions"]).all() and (o["orders"] <= o["clicks"]).all()
    assert np.allclose(o["spend"], o["clicks"] * o["cpc"])


def test_policy_outputs_valid(cfg):
    w = world(cfg)
    for name, f in pol.POLICIES.items():
        act, reason = f(w.observed, cfg["policies"], cfg["traffic"]["margin"])
        assert len(act) == len(reason) == len(w.observed), name
        assert set(np.unique(act)) <= {pol.KEEP, pol.EXCLUDE, pol.REVIEW}
        assert all(r.split(":")[0] in {"keep", "exclude", "review"} for r in reason)


def test_no_auto_exclusion_without_evidence(cfg):
    w = world(cfg)
    few = w.observed["clicks"].values < cfg["policies"]["min_clicks_for_evidence"]
    for f in [pol.calibrated_cost_sensitive, pol.risk_aware_with_review, pol.bayesian_pooled_prior]:
        act, _ = f(w.observed, cfg["policies"], cfg["traffic"]["margin"])
        assert not (act[few] == pol.EXCLUDE).any()


def test_risk_aware_never_auto_excludes_protected_terms(cfg):
    w = world(cfg)
    act, _ = pol.risk_aware_with_review(w.observed, cfg["policies"], cfg["traffic"]["margin"])
    protected = (w.observed["pcal_E"] + w.observed["pcal_S"]).values >= cfg["policies"]["protect_if_p_exact_or_substitute_above"]
    assert not (act[protected] == pol.EXCLUDE).any()
    assert (act == pol.REVIEW).sum() <= int(cfg["policies"]["review_budget_share"] * len(act))


def test_posterior_moves_with_evidence(cfg):
    obs = world(cfg).observed.iloc[:2].copy()
    obs[["clicks", "orders", "cpc", "price"]] = [[200, 0, 1.0, 30.0], [200, 60, 1.0, 30.0]]
    p, _ = pol.posterior_p_unprofitable(obs, 50, 0.35)
    assert p[0] > 0.99 and p[1] < 0.01


def test_scoring_no_double_counting(cfg):
    from searchguard.run_simulation import score
    w = world(cfg)
    n = len(w.observed)
    keep = score(w, np.full(n, pol.KEEP), 2.0)
    excl = score(w, np.full(n, pol.EXCLUDE), 2.0)
    assert keep["net_utility"] == pytest.approx(w.truth["eval_contribution"].sum())
    assert excl["net_utility"] == 0 and excl["spend_removed"] == pytest.approx(w.truth["eval_spend"].sum())
    rev = score(w, np.full(n, pol.REVIEW), 2.0)
    assert rev["net_utility"] == pytest.approx(w.truth["eval_contribution"][w.truth["valuable"]].sum() - 2.0 * n)


def test_new_metrics_definitions(cfg):
    from searchguard.run_simulation import score
    w = world(cfg)
    n = len(w.observed)
    keep = score(w, np.full(n, pol.KEEP), 2.0)
    assert keep["wasted_spend"] == pytest.approx(w.truth["eval_spend"][~w.truth["valuable"]].sum())
    assert keep["missed_profitable_orders"] == 0 and np.isnan(keep["incorrect_block_rate"])
    block = score(w, np.full(n, pol.EXCLUDE), 2.0)
    assert block["wasted_spend"] == 0
    assert block["missed_profitable_orders"] == pytest.approx(w.truth["eval_orders"][w.truth["valuable"]].sum())
    assert block["incorrect_block_rate"] == pytest.approx(w.truth["valuable"].mean())


def test_calibrated_relevance_only_uses_calibrated_probabilities(cfg):
    w = world(cfg)
    obs = w.observed.copy()
    obs["p_I"], obs["pcal_I"] = 0.9, 0.1          # uncalibrated says irrelevant, calibrated says not
    act, _ = pol.relevance_only_calibrated(obs, cfg["policies"], cfg["traffic"]["margin"])
    assert (act == pol.KEEP).all()
