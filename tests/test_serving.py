"""API and monitoring tests with a small model trained on toy data (no ESCI data needed)."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from searchguard.calibration.methods import TemperatureScaling  # noqa: E402
from searchguard.models.tfidf_lr import TfidfLR  # noqa: E402
from searchguard.monitoring.drift import psi_categorical, psi_numeric, report  # noqa: E402
from searchguard.serving import app as app_module  # noqa: E402
from searchguard.serving.model import ServedModel, product_text, to_frame  # noqa: E402

ITEMS = [("wireless mouse", "Wireless Optical Mouse", "E"), ("wireless mouse", "Mouse Pad Large", "C"),
         ("wireless mouse", "Wired USB Mouse", "S"), ("wireless mouse", "Garlic Press Steel", "I"),
         ("running shoes men", "Men's Running Shoe Lightweight", "E"), ("running shoes men", "Women's Running Shoe", "S"),
         ("running shoes men", "Athletic Socks 6 Pack", "C"), ("running shoes men", "Coffee Mug Ceramic", "I")]


def toy_frame(n_rep=12):
    rows = []
    for r in range(n_rep):
        for q, t, y in ITEMS:
            rows.append({"query": f"{q} {['', 'best', 'cheap'][r % 3]}".strip(), "product_title": t,
                         "product_brand": "acme", "product_color": "black", "esci_label": y})
    df = to_frame(rows)
    df["query_id"] = pd.factorize(df["query"])[0]
    return df


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    df = toy_frame()
    m = TfidfLR(C=1.0, seed=0).fit(df)
    cal = TemperatureScaling()
    cal.T = 1.5
    p = tmp_path_factory.mktemp("m") / "toy.joblib"
    joblib.dump({"model": m, "calibrator": cal, "meta": {"model_version": "toy", "temperature": 1.5}}, p)
    return p


@pytest.fixture()
def client(model_path, monkeypatch):
    monkeypatch.setenv("SEARCHGUARD_MODEL", str(model_path))
    monkeypatch.setattr(app_module, "_model", None)
    return TestClient(app_module.app)


def test_product_text_matches_ingestion_recipe():
    assert product_text("Title", "Acme", "", "bullet one") == "Title | brand: Acme | bullet one"
    assert product_text("Title", "", "Red") == "Title | color: Red"
    assert len(product_text("T", bullets="x" * 900)) == len("T | ") + 500


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_version"] == "toy" and len(r["model_sha256"]) == 12


def test_predict_returns_calibrated_probabilities(client):
    r = client.post("/predict", json={"query": "wireless mouse", "products": [
        {"product_id": "1", "title": "Wireless Optical Mouse"}, {"product_id": "2", "title": "Garlic Press Steel"}]})
    assert r.status_code == 200
    res = r.json()["results"]
    for x in res:
        assert abs(sum(x["probabilities"].values()) - 1) < 1e-3 and x["label"] in "ESCI"
        assert not x["reason"].startswith("exclude")  # relevance alone never excludes
    assert res[0]["probabilities"]["E"] > res[1]["probabilities"]["E"]


def test_predict_validates_input(client):
    assert client.post("/predict", json={"query": "", "products": [{"title": "x"}]}).status_code == 422
    assert client.post("/predict", json={"query": "x", "products": []}).status_code == 422


def test_predict_batch_csv(client):
    csv = "query,product_title\nwireless mouse,Wireless Optical Mouse\nrunning shoes men,Coffee Mug Ceramic\n"
    r = client.post("/predict_batch", files={"file": ("in.csv", csv, "text/csv")})
    assert r.status_code == 200
    out = pd.read_csv(io.StringIO(r.text))
    assert len(out) == 2 and {"p_E", "p_I", "label", "model_version"} <= set(out.columns)
    bad = client.post("/predict_batch", files={"file": ("in.csv", "query\nx\n", "text/csv")})
    assert bad.status_code == 422


def test_decide_batch(client):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        q, t, y = ITEMS[i % len(ITEMS)]
        clicks = int(rng.integers(0, 60))
        rows.append({"query": q, "product_title": t, "clicks": clicks,
                     "orders": 0 if y == "I" else int(rng.binomial(clicks, 0.08)), "cpc": 0.6, "price": 45})
    csv = pd.DataFrame(rows).to_csv(index=False)
    r = client.post("/decide_batch", files={"file": ("t.csv", csv, "text/csv")})
    assert r.status_code == 200
    out = pd.read_csv(io.StringIO(r.text))
    assert set(out["action"]) <= {"keep", "exclude_exact_match_negative", "human_review"}
    assert (out.loc[out["clicks"] < 5, "action"] != "exclude_exact_match_negative").all()
    protected = out["p_exact_or_substitute"] >= 0.5
    assert (out.loc[protected, "action"] != "exclude_exact_match_negative").all()
    few = client.post("/decide_batch", files={"file": ("t.csv", pd.DataFrame(rows[:10]).to_csv(index=False), "text/csv")})
    assert few.status_code == 422
    bad = pd.DataFrame(rows)
    bad.loc[0, "orders"] = bad.loc[0, "clicks"] + 1
    assert client.post("/decide_batch", files={"file": ("t.csv", bad.to_csv(index=False), "text/csv")}).status_code == 422


def test_psi_behaviour():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi_numeric(a, b) < 0.02
    assert psi_numeric(a, b + 1.0) > 0.25
    assert psi_categorical(pd.Series(list("aabb")), pd.Series(list("aabb"))) == pytest.approx(0, abs=1e-9)


def test_monitor_flags_shuffled_products(model_path):
    sm = ServedModel.load(model_path)
    ref = toy_frame()
    cur = ref.copy()
    perm = np.random.default_rng(1).permutation(len(cur))
    for c in ["product_title", "product_text"]:
        cur[c] = cur[c].values[perm]
    from searchguard.models import lexical
    from searchguard.models.tfidf_lr import short_product
    kw = lambda d: lexical.keyword_overlap(d["query"].tolist(), short_product(d))  # noqa: E731
    same = report(ref, sm.predict(ref), kw(ref), ref, sm.predict(ref), kw(ref), True)
    assert same["alerts"] == [] and same["performance"]["macro_f1_change_vs_reference"] == 0
    shifted = report(ref, sm.predict(ref), kw(ref), cur, sm.predict(cur), kw(cur), False)
    assert any(a.startswith("keyword_overlap") for a in shifted["alerts"])
