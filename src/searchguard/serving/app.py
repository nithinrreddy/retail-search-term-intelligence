"""SearchGuard relevance and decision-support API (FastAPI).

    uvicorn searchguard.serving.app:app --port 8000      # docs at http://localhost:8000/docs

Endpoints
- GET  /health          model loaded, version, file hash
- POST /predict         one query with its candidate products -> calibrated relevance per product
- POST /predict_batch   CSV upload (query, product_title, ...) -> CSV with probabilities
- POST /decide_batch    CSV of search terms WITH their own click/order history -> keep / exclude / review
                        from the risk-aware policy of Phase 4, with a reason code per term

Relevance alone never produces "exclude": in Phases 3-4 it did not pay. Exclusions need performance
evidence, and every exclusion is an exact-match negative keyword for that query and product only.
The decision rules were evaluated only in a simulator; no real advertising outcome has been measured.
"""

from __future__ import annotations

import io
import os
import time

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from searchguard.evaluation.metrics import LABELS
from searchguard.models import lexical
from searchguard.models.tfidf_lr import short_product
from searchguard.paths import CONFIGS
from searchguard.serving.model import DEFAULT_MODEL_PATH, ServedModel, to_frame
from searchguard.simulation import policies as pol

API_VERSION = "0.1.0"
MAX_ROWS = 20_000
ACTION = {pol.KEEP: "keep", pol.EXCLUDE: "exclude_exact_match_negative", pol.REVIEW: "human_review"}
POLICY_CFG = yaml.safe_load(open(CONFIGS / "simulation_v1.yaml"))["policies"]

app = FastAPI(title="SearchGuard API", version=API_VERSION,
              description="Query-product relevance (ESCI-trained TF-IDF + LR, temperature-scaled) and "
                          "decision support evaluated only in simulation. Not deployed for any advertiser.")
_model: ServedModel | None = None


def model() -> ServedModel:
    global _model
    if _model is None:
        path = os.environ.get("SEARCHGUARD_MODEL", str(DEFAULT_MODEL_PATH))
        try:
            _model = ServedModel.load(path)
        except FileNotFoundError:
            raise HTTPException(503, f"model file not found at {path}; run python -m searchguard.serving.export_model")
    return _model


class Product(BaseModel):
    product_id: str | None = None
    title: str = Field(min_length=1)
    brand: str = ""
    color: str = ""
    bullets: str = ""


class PredictRequest(BaseModel):
    query: str = Field(min_length=1)
    products: list[Product] = Field(min_length=1, max_length=500)


def versions(m: ServedModel) -> dict:
    return {"api_version": API_VERSION, "model_version": m.meta["model_version"], "model_sha256": m.meta["sha256"][:12]}


@app.get("/health")
def health():
    m = model()
    return {"status": "ok", **versions(m), "labels": LABELS, "temperature": m.meta["temperature"]}


@app.post("/predict")
def predict(req: PredictRequest):
    m = model()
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
def predict_batch(file: UploadFile = File(...)):
    """CSV columns: query, product_title; optional product_brand, product_color, product_bullets."""
    m = model()
    df = to_frame(read_csv(file, ["query", "product_title"]).to_dict("records"))
    out = m.predict(df)
    res = df.drop(columns=["product_text"]).assign(
        **{f"p_{l}": out[f"pcal_{l}"].round(4) for l in LABELS}, label=out["label"],
        confidence=out["confidence"].round(4), reason=out["relevance_reason"],
        model_version=m.meta["model_version"])
    return csv_response(res, "predictions.csv")


@app.post("/decide_batch")
def decide_batch(file: UploadFile = File(...),
                 margin: float = Query(0.35, gt=0, le=1, description="contribution margin on sales")):
    """CSV columns: query, product_title, clicks, orders, cpc, price (optional: product_brand,
    product_color, product_bullets, impressions). Needs at least 50 terms: the prior is estimated
    from the batch itself."""
    m = model()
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
