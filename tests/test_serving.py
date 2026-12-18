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
    monkeypatch.setenv("SEARCHGUARD_BACKEND", "tfidf")
    monkeypatch.setattr(app_module, "_models", {})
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


def test_demo_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "SearchGuard" in r.text and "/decide" in r.text and "simulator" in r.text


def decide(client, **kw):
    body = {"query": "wireless mouse", "product": {"title": "Wireless Optical Mouse"},
            "other_products": [{"title": "Garlic Press Steel"}], "clicks": 100, "orders": 0, "cpc": 0.6, "price": 45}
    body.update(kw)
    return client.post("/decide", json=body)


def test_decide_rules(client):
    early = decide(client, clicks=3).json()
    assert early["action"] == "keep" and early["reason"] == "keep:insufficient_evidence"
    good = decide(client, clicks=120, orders=10).json()
    assert good["action"] == "keep" and good["economics"]["p_unprofitable"] < 0.7
    bad = decide(client).json()
    assert bad["economics"]["p_unprofitable"] > 0.9
    assert bad["action"] == ("human_review" if bad["relevance"]["protected"] else "exclude_exact_match_negative")
    assert bad["economics"]["breakeven_cvr"] == round(0.6 / (0.35 * 45), 4)
    assert decide(client, orders=200).status_code == 422


@pytest.fixture(scope="module")
def tiny_classifier_dir(tmp_path_factory):
    """A tiny, randomly initialised 4-class DistilBERT saved like the Phase 2 checkpoint (no downloads)."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    d = tmp_path_factory.mktemp("tiny_ce")
    (d / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "onion", "croutons"]))
    tok = tr.BertTokenizerFast.from_pretrained(str(d))
    tok.save_pretrained(d)
    torch.manual_seed(0)
    cfg = tr.DistilBertConfig(vocab_size=8, dim=16, n_layers=1, n_heads=2, hidden_dim=32, max_position_embeddings=64,
                              num_labels=4, id2label=dict(enumerate("ESCI")), label2id={l: i for i, l in enumerate("ESCI")})
    tr.DistilBertForSequenceClassification(cfg).save_pretrained(d)
    return d


def test_distilbert_backend(tiny_classifier_dir, monkeypatch):
    monkeypatch.setenv("SEARCHGUARD_BACKEND", "distilbert")
    monkeypatch.setenv("SEARCHGUARD_DISTILBERT_DIR", str(tiny_classifier_dir))
    monkeypatch.setattr(app_module, "_models", {})
    c = TestClient(app_module.app)
    h = c.get("/health").json()
    assert h["model_version"] == "distilbert_temperature_v1" and h["model_name"].startswith("DistilBERT")
    r = c.post("/predict", json={"query": "red onion", "products": [{"title": "red onion"}, {"title": "croutons"}]}).json()
    assert len(r["results"]) == 2 and all(abs(sum(x["probabilities"].values()) - 1) < 1e-3 for x in r["results"])
    d = c.post("/decide", json={"query": "red onion", "product": {"title": "croutons"}, "clicks": 3, "orders": 0,
                                "cpc": 0.3, "price": 4.49}).json()
    assert d["action"] == "keep" and d["reason"] == "keep:insufficient_evidence"


def test_user_can_choose_model(tiny_classifier_dir, model_path, monkeypatch):
    monkeypatch.setenv("SEARCHGUARD_BACKEND", "auto")
    monkeypatch.setenv("SEARCHGUARD_DISTILBERT_DIR", str(tiny_classifier_dir))
    monkeypatch.setenv("SEARCHGUARD_MODEL", str(model_path))
    monkeypatch.setattr(app_module, "_models", {})
    c = TestClient(app_module.app)
    h = c.get("/health").json()
    assert h["available_models"] == ["distilbert", "tfidf"] and h["default_model"] == "distilbert"
    body = {"query": "red onion", "products": [{"title": "red onion"}, {"title": "croutons"}]}
    assert c.post("/predict", json=body).json()["model_version"] == "distilbert_temperature_v1"
    assert c.post("/predict", json={**body, "model": "tfidf"}).json()["model_version"] == "toy"
    d = {"query": "red onion", "product": {"title": "croutons"}, "clicks": 3, "orders": 0, "cpc": 0.3, "price": 4.49}
    assert c.post("/decide", json={**d, "model": "tfidf"}).json()["model_version"] == "toy"
    assert c.post("/decide", json={**d, "model": "distilbert"}).json()["model_version"] == "distilbert_temperature_v1"
    assert c.post("/predict", json={**body, "model": "gpt"}).status_code == 422
    csv = "query,product_title\nred onion,croutons\n"
    r = c.post("/predict_batch?model=tfidf", files={"file": ("in.csv", csv, "text/csv")})
    assert r.status_code == 200 and "toy" in r.text
    ms = c.get("/models").json()
    assert [m["key"] for m in ms] == ["distilbert", "tfidf"] and ms[0]["default"]


def test_unavailable_model_is_a_clear_error(model_path, monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCHGUARD_BACKEND", "auto")
    monkeypatch.setenv("SEARCHGUARD_DISTILBERT_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("SEARCHGUARD_MODEL", str(model_path))
    monkeypatch.setattr(app_module, "_models", {})
    c = TestClient(app_module.app)
    assert c.get("/health").json()["available_models"] == ["tfidf"]
    r = c.post("/predict", json={"model": "distilbert", "query": "x", "products": [{"title": "y"}]})
    assert r.status_code == 503 and "not available" in r.json()["detail"]


def test_auto_backend_falls_back_to_tfidf(model_path, monkeypatch, tmp_path):
    from searchguard.serving.model import load_served
    monkeypatch.setenv("SEARCHGUARD_DISTILBERT_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("SEARCHGUARD_MODEL", str(model_path))
    assert load_served("auto").meta["model_version"] == "toy"


def test_demo_scenarios_file_is_complete():
    """Every demo search has the fields the page and the regression check rely on, and human labels are valid."""
    import json
    from searchguard.serving.app import DEMO_PAGE
    searches = json.loads((DEMO_PAGE.parent / "scenarios.json").read_text())["searches"]
    assert len(searches) >= 5
    for q, s in searches.items():
        assert s["query"] == q and s["split"] in {"dev", "calib"}          # never the locked test set
        assert s["ad"]["human_label"] == "E" and s["wrong"]["human_label"] == "I"
        assert len(s["other_labels"]) == len(s["others"]) and set(s["other_labels"]) <= set("ESCI")
        assert s["cpc"] > 0 and s["ad"]["price"] > 0 and s["wrong"]["price"] > 0 and 0 < s["margin"] <= 100
        assert set(s["situations"]) == {"Proven winner", "Too early to tell", "Relevant but not selling", "Wasting money"}
        for v in s["situations"].values():
            assert 0 <= v["orders"] <= v["clicks"]
    assert sum("known_failure" in s for s in searches.values()) >= 1   # at least one genuine model error is shown


def test_experiments_page_and_data(client):
    page = client.get("/experiments")
    assert page.status_code == 200 and "Simulated" in page.text and "Real data" in page.text
    d = client.get("/experiments/data").json()
    assert d["esci"]["test_pairs"] == 181701
    fams = {r["family"] for r in d["simulation"]["scenarios"]["aligned"]}
    assert {"1", "2", "3", "4"} <= fams                      # never / relevance-only / financial-only / combined
    sg = next(r for r in d["simulation"]["scenarios"]["aligned"] if r["key"] == "Risk-aware + human review")
    lo, hi = sg["minus_never_block"]["ci95_over_trials"]
    assert lo <= sg["minus_never_block"]["mean"] <= hi


def test_decide_explains_its_maths(client):
    d = decide(client, clicks=120, orders=10).json()
    e = d["economics"]
    assert e["prior"]["alpha"] == pytest.approx(50 * 0.03) and e["prior"]["beta"] == pytest.approx(50 * 0.97)
    assert e["posterior"]["alpha"] == pytest.approx(1.5 + 10) and e["posterior"]["beta"] == pytest.approx(48.5 + 110)
    assert e["estimated_cvr"] == pytest.approx(11.5 / (11.5 + 158.5), abs=1e-4)
    assert e["profit_per_sale"] == pytest.approx(45 * 0.35) and e["breakeven_impossible"] is False
    assert "not connected" not in d["note"] and "nothing is sent to Amazon Ads" in d["note"]


def test_decide_impossible_breakeven_and_zero_clicks(client):
    d = decide(client, cpc=100.0, price=20.0, clicks=50, orders=0).json()      # one click costs more than a sale earns
    assert d["economics"]["breakeven_impossible"] is True and d["economics"]["p_unprofitable"] == 1.0
    assert d["action"] in {"exclude_exact_match_negative", "human_review"}
    z = decide(client, clicks=0, orders=0).json()
    assert z["action"] == "keep" and z["economics"]["observed_cvr"] is None


@pytest.mark.parametrize("bad", [{"cpc": 0}, {"price": -5}, {"margin": 0}, {"margin": 1.2}, {"account_cvr": 0},
                                 {"clicks": -1}, {"orders": 500}, {"clicks": "many"}])
def test_decide_rejects_invalid_inputs(client, bad):
    assert decide(client, **bad).status_code == 422


def test_distilbert_missing_files_are_named(tmp_path):
    pytest.importorskip("torch")
    from searchguard.serving.model import DistilBertServed
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="model.safetensors.*tokenizer.json|tokenizer_config.json"):
        DistilBertServed(tmp_path, 1.8, 128, 8)
