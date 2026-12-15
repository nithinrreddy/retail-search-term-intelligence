"""Metrics, randomised grouped CV and the grouped bootstrap, on hand-checkable inputs."""

import numpy as np
import pandas as pd
import pytest

from searchguard.evaluation import bootstrap as bs
from searchguard.evaluation.grouped_cv import fold_assignment, randomized_group_kfold
from searchguard.evaluation.metrics import (LABELS, classification_metrics, ece_top_label, expected_gain,
                                            multiclass_brier, per_query_ndcg)

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def test_groups_never_split_and_repeats_differ():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 40, 300)
    a = fold_assignment(groups, 5, seed=1)
    b = fold_assignment(groups, 5, seed=2)
    for g in np.unique(groups):
        assert len(set(a[groups == g])) == 1 and len(set(b[groups == g])) == 1
    assert (a != b).any(), "different seeds must give different fold assignments"
    assert (fold_assignment(groups, 5, seed=1) == a).all(), "same seed must reproduce"
    sizes = np.bincount(a)
    assert sizes.max() - sizes.min() <= np.bincount(groups).max()


def test_every_row_tested_once():
    groups = np.repeat(np.arange(20), 3)
    seen = np.concatenate([te for _, te in randomized_group_kfold(groups, 4, seed=0)])
    assert sorted(seen) == list(range(60))


def test_ndcg_hand_example():
    # one query, candidates ranked [S, E, I]; ideal [E, S, I]
    df = pd.DataFrame({"query_id": [1, 1, 1], "product_id": ["a", "b", "c"], "esci_label": ["S", "E", "I"],
                       "score": [3.0, 2.0, 1.0]})
    dcg = 0.1 / np.log2(2) + 1.0 / np.log2(3)
    idcg = 1.0 / np.log2(2) + 0.1 / np.log2(3)
    assert per_query_ndcg(df, "score", GAINS).iloc[0] == pytest.approx(dcg / idcg)
    assert per_query_ndcg(df, "score", GAINS, k=1).iloc[0] == pytest.approx(0.1)


def test_ndcg_zero_ideal_is_nan():
    df = pd.DataFrame({"query_id": [1, 1], "product_id": ["a", "b"], "esci_label": ["I", "I"], "score": [1.0, 0.0]})
    assert np.isnan(per_query_ndcg(df, "score", GAINS).iloc[0])


def test_brier_and_ece_known_values():
    probs = np.array([[1, 0, 0, 0], [0.5, 0.5, 0, 0]], dtype=float)
    y = ["E", "S"]
    assert multiclass_brier(probs, y) == pytest.approx((0 + 0.5) / 2)
    assert ece_top_label(np.array([[1.0, 0, 0, 0]] * 4), ["E"] * 4, n_bins=2) == pytest.approx(0.0)


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(3)
    y, p = rng.choice(LABELS, 500), rng.choice(LABELS, 500)
    assert classification_metrics(y, p)["macro_f1"] == pytest.approx(f1_score(y, p, labels=LABELS, average="macro"))


def test_bootstrap_resamples_queries_and_full_weight_equals_point():
    rng = np.random.default_rng(4)
    q = np.repeat(np.arange(50), 4)
    y, p = rng.choice(LABELS, 200), rng.choice(LABELS, 200)
    qi = pd.Index(np.arange(50))
    conf = bs.per_query_confusion(q, y, p, qi)
    ones = np.ones((1, 50), dtype=np.int32)
    assert bs.macro_f1_resamples(conf, ones)[0] == pytest.approx(classification_metrics(y, p)["macro_f1"])
    W = bs.query_weights(50, 10, seed=0)
    assert (W.sum(1) == 50).all()


def test_expected_gain_order():
    probs = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    assert list(expected_gain(probs, GAINS)) == [1.0, 0.1, 0.01, 0.0]
