"""Calibration methods and evaluation helpers on synthetic, hand-checkable inputs."""

import numpy as np
import pandas as pd
import pytest

from searchguard.calibration import evaluation as ev
from searchguard.calibration.methods import TemperatureScaling, VectorScaling, nll, to_logits
from searchguard.evaluation import bootstrap as bs
from searchguard.evaluation.metrics import LABELS


def overconfident(n=4000, seed=0):
    """True probabilities from a Dirichlet; the 'model' sharpens them (logits x 2.5): overconfident."""
    rng = np.random.default_rng(seed)
    true_p = rng.dirichlet(np.ones(4) * 0.8, n)
    y = np.array([rng.choice(4, p=p) for p in true_p])
    z = np.log(true_p) * 2.5
    probs = np.exp(z - z.max(1, keepdims=True))
    return probs / probs.sum(1, keepdims=True), y


def test_temperature_never_changes_argmax_and_recovers_sharpening():
    probs, y = overconfident()
    ts = TemperatureScaling().fit(probs, y)
    out = ts.transform(probs)
    assert (out.argmax(1) == probs.argmax(1)).all()
    assert np.allclose(out.sum(1), 1)
    assert ts.T == pytest.approx(2.5, rel=0.15)  # the sharpening factor that was applied
    assert nll(to_logits(out), y) < nll(to_logits(probs), y)
    assert ev.top_label_ece(out, y) < ev.top_label_ece(probs, y)


def test_vector_scaling_fixes_a_class_bias():
    rng = np.random.default_rng(1)
    probs, y = overconfident(seed=1)
    biased = probs * np.array([3.0, 1, 1, 1])
    biased /= biased.sum(1, keepdims=True)
    vs = VectorScaling().fit(biased, y)
    assert ev.classwise_ece(vs.transform(biased), y) < ev.classwise_ece(biased, y)


def test_ece_zero_when_confidence_equals_accuracy():
    probs = np.tile([0.5, 0.5, 0, 0], (1000, 1)).astype(float)
    y = np.array([0, 1] * 500)  # argmax is class 0, right half the time, confidence 0.5
    assert ev.top_label_ece(probs, y) == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_with_unit_weights_reproduces_point_estimates():
    probs, y = overconfident(n=600, seed=2)
    q = np.repeat(np.arange(150), 4)
    qi = pd.Index(np.arange(150))
    B = ev.QueryBootstrap(q, np.ones((1, 150), dtype=np.int32), qi)
    assert B.ece(probs, y, 15)[0] == pytest.approx(ev.top_label_ece(probs, y, 15))
    assert B.mean(ev.brier_rows(probs, y))[0] == pytest.approx(ev.brier_rows(probs, y).mean())
    W = bs.query_weights(150, 5, seed=0)
    assert (ev.QueryBootstrap(q, W, qi).ece(probs, y, 15) >= 0).all()


def test_decisions_and_costs():
    costs = {"keep": {"E": 0, "S": 0, "C": 0.5, "I": 1}, "exclude": {"E": 10, "S": 3, "C": 1, "I": 0}}
    probs = np.array([[0.05, 0.0, 0.0, 0.95],   # expected exclude cost 0.5 < keep 0.95 -> exclude
                      [0.30, 0.0, 0.0, 0.70],   # exclude 3.0 > keep 0.7 -> keep
                      [0.0, 0.0, 0.0, 1.0]])
    act = ev.decide(probs, costs, "expected_cost")
    assert act.tolist() == [1, 0, 1]
    y = np.array([LABELS.index("I"), LABELS.index("E"), LABELS.index("E")])
    assert ev.realised_cost(act, y, costs, 0.3).tolist() == [0.0, 0.0, 10.0]
    # review: reviewer picks the cheaper action, plus the review cost
    assert ev.realised_cost(np.array([2]), np.array([LABELS.index("E")]), costs, 0.3).tolist() == [0.3]


def test_review_threshold_hits_budget():
    probs, _ = overconfident(n=5000, seed=3)
    tau = ev.review_threshold(probs, 0.10)
    assert (probs.max(1) < tau).mean() == pytest.approx(0.10, abs=0.002)
