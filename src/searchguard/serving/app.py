"""SearchGuard relevance and decision-support API (FastAPI).

    uvicorn searchguard.serving.app:app --port 8000      # docs at http://localhost:8000/docs

Endpoints
- GET  /                demo page (plain HTML, calls the endpoints below)
- GET  /health          model loaded, version, file hash
- POST /predict         one query with its candidate products -> calibrated relevance per product
- POST /predict_batch   CSV upload (query, product_title, ...) -> CSV with probabilities
- POST /decide          one search term + its history -> keep / exclude / review, with the numbers behind it
- POST /decide_batch    CSV of search terms WITH their own click/order history -> keep / exclude / review
                        from the risk-aware policy of Phase 4, with a reason code per term

Relevance alone never produces "exclude": in Phases 3-4 it did not pay. Exclusions need performance
evidence, and every exclusion is an exact-match negative keyword for that query and product only.
The decision rules were evaluated only in a simulator; no real advertising outcome has been measured.
"""

from __future__ import annotations

import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from scipy.stats import beta
from pydantic import BaseModel, Field

from searchguard.evaluation.metrics import LABELS
from searchguard.models import lexical
from searchguard.models.tfidf_lr import short_product
from searchguard.paths import CONFIGS, REPORTS
from searchguard.serving.model import BACKENDS, available_backends, default_backend, load_served, to_frame
from searchguard.simulation import policies as pol

API_VERSION = "0.1.0"
MAX_ROWS = 20_000
ACTION = {pol.KEEP: "keep", pol.EXCLUDE: "exclude_exact_match_negative", pol.REVIEW: "human_review"}
POLICY_CFG = yaml.safe_load(open(CONFIGS / "simulation_v1.yaml"))["policies"]

@asynccontextmanager
async def lifespan(_app):
    """Load every available model at start-up, so the first page view is not a slow one."""
    for name in available_backends():
        try:
            model(name)
        except HTTPException:
            pass
    yield


app = FastAPI(title="SearchGuard API", version=API_VERSION, lifespan=lifespan,
              description="Query-product relevance (ESCI-trained DistilBERT or TF-IDF + LR, temperature-scaled) and "
                          "decision support evaluated only in simulation. Not deployed for any advertiser.")
_models: dict = {}


def model(name: str | None = None):
    """Load (once) and return a model: 'distilbert', 'tfidf', or None for the default."""
    name = name or default_backend()
    if name not in BACKENDS:
        raise HTTPException(422, f"unknown model {name!r}; choose one of {list(BACKENDS)}")
    if name not in _models:
        if name not in available_backends():
            raise HTTPException(503, f"model {name!r} is not available here (missing files or torch). "
                                     "TF-IDF: python -m searchguard.serving.export_model; DistilBERT: put the "
                                     "checkpoint folder in artifacts/serving/distilbert and install torch")
        _models[name] = load_served(name)
    return _models[name]


ModelChoice = Query(None, alias="model", description="relevance model: distilbert or tfidf (default: best available)")


class Product(BaseModel):
    product_id: str | None = None
    title: str = Field(min_length=1)
    brand: str = ""
    color: str = ""
    bullets: str = ""


class PredictRequest(BaseModel):
    model: str | None = Field(None, description="distilbert or tfidf (default: best available)")
    query: str = Field(min_length=1)
    products: list[Product] = Field(min_length=1, max_length=500)


def versions(m) -> dict:
    return {"api_version": API_VERSION, "model_version": m.meta["model_version"], "model_sha256": m.meta["sha256"][:12]}


DEMO_PAGE = Path(__file__).parent / "static" / "demo.html"


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(DEMO_PAGE, media_type="text/html")


FAMILIES = [("Never block", "1", "No exclusion"),
            ("Relevance only: keyword overlap", "2", "Keyword-based exclusion"),
            ("Relevance only: uncalibrated model", "2", "Fixed-threshold ML (uncalibrated P(I) >= 0.5)"),
            ("Relevance only: calibrated model", "2", "Relevance-only (calibrated P(I) >= 0.5)"),
            ("Financial only: 10 clicks, 0 orders", "3", "Performance rule (>= 10 clicks, 0 orders)"),
            ("Financial only: Bayesian", "3", "Bayesian CVR, pooled prior (no relevance model)"),
            ("Combined: Bayesian + relevance prior", "4", "Calibrated cost-sensitive (Bayesian CVR)"),
            ("SearchGuard: combined + human review", "4", "Risk-aware + human review"),
            ("Oracle (knows the hidden answer)", "ref", "Oracle (knows true value; reference only)")]


@app.get("/experiments", include_in_schema=False)
def experiments_page():
    return FileResponse(DEMO_PAGE.parent / "experiments.html", media_type="text/html")


@app.get("/experiments/data")
def experiments_data():
    """Verified results for the Experiments page: real-data ESCI results and simulated policy results, kept separate."""
    try:
        esci = json.load(open(REPORTS / "results_summary.json"))
        sim = json.load(open(REPORTS / "simulation" / "policy_comparison.json"))
    except FileNotFoundError as e:
        raise HTTPException(503, f"results not found ({e.filename}); run python -m searchguard.report_results "
                                 "and python -m searchguard.run_simulation")
    scen = {}
    for s, r in sim["results"].items():
        scen[s] = [{"label": label, "family": fam, "key": key,
                    "minus_never_block": r["policies"][key]["minus_no_exclusion"],
                    "absolute": r["policies"][key]["absolute"]} for label, fam, key in FAMILIES]
    c = sim["config"]
    return {"esci": esci,
            "simulation": {"terms": sim["terms"], "worlds": c["trials"], "history_weeks": c["history_periods"],
                           "scoring_weeks": c["eval_periods"], "review_cost": c["policies"]["review_cost_usd"],
                           "review_budget_share": c["policies"]["review_budget_share"], "scenarios": scen,
                           "relevance_prior_minus_pooled_prior": {s: r["relevance_prior_minus_pooled_prior"] for s, r in sim["results"].items()},
                           "threshold_sensitivity": sim["threshold_sensitivity"],
                           "leakage_checks": {s: {"metrics_only_macro_f1": v["metrics_only_classifier_macro_f1"],
                                                  "majority_macro_f1": v["majority_class_macro_f1_reference"]}
                                              for s, v in sim["leakage_and_realism_checks"].items()}}}


@app.get("/scenarios", include_in_schema=False)
def scenarios():
    return FileResponse(DEMO_PAGE.parent / "scenarios.json", media_type="application/json")


@app.get("/health")
def health():
    m = model()
    return {"status": "ok", **versions(m), "model_name": m.meta.get("model_name"),
            "test_macro_f1": m.meta.get("test_macro_f1"), "labels": LABELS, "temperature": m.meta["temperature"],
            "default_model": default_backend(), "available_models": available_backends()}


@app.get("/models")
def models():
    """Every model this server can run, with its locked-test macro F1 (loads each one once)."""
    out = []
    for name in BACKENDS:
        if name in available_backends():
            m = model(name)
            out.append({"key": name, "name": m.meta.get("model_name"), "model_version": m.meta["model_version"],
                        "test_macro_f1": m.meta.get("test_macro_f1"), "default": name == default_backend()})
        else:
            out.append({"key": name, "available": False})
    return out


@app.post("/predict")
def predict(req: PredictRequest):
    m = model(req.model)
    t = time.perf_counter()
    df = to_frame([{"query": req.query, "query_id": 0, "product_title": p.title, "product_brand": p.brand,
                    "product_color": p.color, "product_bullets": p.bullets} for p in req.products])
    out = m.predict(df)
    results = [{"product_id": p.product_id, "label": r.label, "confidence": round(float(r.confidence), 4),
                "probabilities": {l: round(float(getattr(r, f"pcal_{l}")), 4) for l in LABELS},
                "reason": r.relevance_reason}
               for p, r in zip(req.products, out.itertuples())]
    return {**versions(m), "query": req.query, "results": results,
            "latency_ms": round((time.perf_counter() - t) * 1000, 2)}


def read_csv(file: UploadFile, required: list[str]) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(file.file.read()), dtype={"query": str, "product_title": str})
    except Exception as e:  # malformed upload
        raise HTTPException(400, f"could not read CSV: {e}")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(422, f"missing columns: {missing}")
    if not 0 < len(df) <= MAX_ROWS:
        raise HTTPException(422, f"CSV must have 1 to {MAX_ROWS:,} rows")
    if df["query"].isna().any() or df["product_title"].isna().any():
        raise HTTPException(422, "query and product_title must not be empty")
    return df


def csv_response(df: pd.DataFrame, name: str) -> StreamingResponse:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={name}"})


@app.post("/predict_batch")
def predict_batch(file: UploadFile = File(...), model_name: str | None = ModelChoice):
    """CSV columns: query, product_title; optional product_brand, product_color, product_bullets."""
    m = model(model_name)
    df = to_frame(read_csv(file, ["query", "product_title"]).to_dict("records"))
    out = m.predict(df)
    res = df.drop(columns=["product_text"]).assign(
        **{f"p_{l}": out[f"pcal_{l}"].round(4) for l in LABELS}, label=out["label"],
        confidence=out["confidence"].round(4), reason=out["relevance_reason"],
        model_version=m.meta["model_version"])
    return csv_response(res, "predictions.csv")


@app.post("/decide_batch")
def decide_batch(file: UploadFile = File(...), model_name: str | None = ModelChoice,
                 margin: float = Query(0.35, gt=0, le=1, description="contribution margin on sales")):
    """CSV columns: query, product_title, clicks, orders, cpc, price (optional: product_brand,
    product_color, product_bullets, impressions). Needs at least 50 terms: the prior is estimated
    from the batch itself."""
    m = model(model_name)
    raw = read_csv(file, ["query", "product_title", "clicks", "orders", "cpc", "price"])
    if len(raw) < 50:
        raise HTTPException(422, "decide_batch needs at least 50 search terms (the prior is estimated from the batch)")
    num = raw[["clicks", "orders", "cpc", "price"]].apply(pd.to_numeric, errors="coerce")
    if num.isna().any().any() or (num < 0).any().any() or (num["orders"] > num["clicks"]).any() or (num["price"] <= 0).any():
        raise HTTPException(422, "clicks, orders, cpc, price must be numbers >= 0, price > 0 and orders <= clicks")
    df = to_frame(raw.to_dict("records"))
    out = m.predict(df)
    obs = pd.DataFrame({
        "term_id": np.arange(len(df)), "query_id": df["query_id"].values,
        "impressions": pd.to_numeric(raw.get("impressions", pd.Series(np.nan, index=raw.index)), errors="coerce").values,
        "clicks": num["clicks"].values, "orders": num["orders"].values,
        "spend": num["clicks"].values * num["cpc"].values, "sales": num["orders"].values * num["price"].values,
        "cpc": num["cpc"].values, "price": num["price"].values,
        "keyword_overlap": lexical.keyword_overlap(df["query"].tolist(), short_product(df)),
        **{f"p_{l}": out[f"p_{l}"].values for l in LABELS}, **{f"pcal_{l}": out[f"pcal_{l}"].values for l in LABELS}})
    act, reason = pol.risk_aware_with_review(obs, POLICY_CFG, margin)
    p_unprof, _ = pol.posterior_p_unprofitable(obs, POLICY_CFG["prior_strength_clicks"], margin)
    res = df.drop(columns=["product_text"]).assign(
        relevance_label=out["label"], p_exact_or_substitute=(out["pcal_E"] + out["pcal_S"]).round(4),
        p_unprofitable=np.round(p_unprof, 4), action=[ACTION[a] for a in act], reason=reason,
        model_version=m.meta["model_version"], note="decision rules evaluated in simulation only")
    return csv_response(res, "decisions.csv")


class DecideRequest(BaseModel):
    model: str | None = Field(None, description="distilbert or tfidf (default: best available)")
    query: str = Field(min_length=1)
    product: Product
    other_products: list[Product] = Field(default_factory=list, max_length=200,
                                          description="other candidates for the same query (improves relevance features)")
    clicks: int = Field(ge=0)
    orders: int = Field(ge=0)
    cpc: float = Field(gt=0, description="average cost per click")
    price: float = Field(gt=0, description="product price")
    margin: float = Field(0.35, gt=0, le=1, description="contribution margin on sales")
    account_cvr: float = Field(0.03, gt=0, lt=1, description="your account's average conversion rate, used as the prior")


@app.post("/decide")
def decide(req: DecideRequest):
    """One search term. The prior is the account's average conversion rate (Phase 4 found a pooled prior did as
    well as a relevance-informed one); relevance is used to protect likely-relevant terms, as in the risk-aware policy."""
    if req.orders > req.clicks:
        raise HTTPException(422, "orders cannot exceed clicks")
    m = model(req.model)
    prods = [req.product, *req.other_products]
    df = to_frame([{"query": req.query, "query_id": 0, "product_title": p.title, "product_brand": p.brand,
                    "product_color": p.color, "product_bullets": p.bullets} for p in prods])
    r = m.predict(df).iloc[0]
    pc, kappa = POLICY_CFG, POLICY_CFG["prior_strength_clicks"]
    a = kappa * req.account_cvr + req.orders
    b = kappa * (1 - req.account_cvr) + req.clicks - req.orders
    breakeven_raw = req.cpc / (req.margin * req.price)
    breakeven = min(breakeven_raw, 1.0)     # >= 100%: even if every click bought, the term could not pay

    p_unprof = float(beta.cdf(breakeven, a, b))
    p_es = float(r.pcal_E + r.pcal_S)
    protected = p_es >= pc["protect_if_p_exact_or_substitute_above"]
    if req.clicks < pc["min_clicks_for_evidence"]:
        action, reason = "keep", "keep:insufficient_evidence"
    elif p_unprof > pc["exclude_if_p_unprofitable_above"]:
        action, reason = (("human_review", "review:likely_relevant_but_unprofitable") if protected
                          else ("exclude_exact_match_negative", "exclude:posterior_unprofitable"))
    elif p_unprof > pc["review_if_p_unprofitable_above"]:
        action, reason = "human_review", "review:uncertain_profitability"
    else:
        action, reason = "keep", "keep:not_confidently_unprofitable"
    return {**versions(m), "action": action, "reason": reason,
            "relevance": {"label": r.label, "probabilities": {l: round(float(getattr(r, f"pcal_{l}")), 4) for l in LABELS},
                          "p_exact_or_substitute": round(p_es, 4), "protected": bool(protected)},
            "economics": {"breakeven_cvr": round(breakeven, 4), "breakeven_impossible": bool(breakeven_raw >= 1.0),
                          "profit_per_sale": round(req.price * req.margin, 2),
                          "prior": {"strength_clicks": kappa, "mean": req.account_cvr,
                                    "alpha": round(kappa * req.account_cvr, 4), "beta": round(kappa * (1 - req.account_cvr), 4)},
                          "posterior": {"alpha": round(a, 4), "beta": round(b, 4)},
                          "observed_cvr": round(req.orders / req.clicks, 4) if req.clicks else None,
                          "estimated_cvr": round(a / (a + b), 4), "p_unprofitable": round(p_unprof, 4),
                          "spend": round(req.clicks * req.cpc, 2),
                          "contribution": round(req.orders * req.price * req.margin - req.clicks * req.cpc, 2)},
            "thresholds": {"min_clicks": pc["min_clicks_for_evidence"], "exclude_above": pc["exclude_if_p_unprofitable_above"],
                           "review_above": pc["review_if_p_unprofitable_above"],
                           "protect_if_p_exact_or_substitute_above": pc["protect_if_p_exact_or_substitute_above"]},
            "note": ("Decision rules were evaluated in simulation only. Blocking is a recommendation (an exact-match "
                     "negative keyword for this search and this ad); nothing is sent to Amazon Ads. Unlike the simulated "
                     "policy, this single-search endpoint uses the advertiser's usual conversion rate as the prior and "
                     "applies no review budget (see docs/decision_policy.md).")}
