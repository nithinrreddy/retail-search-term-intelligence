"""The served relevance model: TF-IDF + LR (Phase 1) with the temperature calibrator (Phase 3).

Why this model and not DistilBERT: DistilBERT's weights live in the author's Google Drive and need a GPU
to train; TF-IDF + LR runs on a laptop CPU and is the best CPU model measured (locked-test macro F1 0.369,
DistilBERT 0.464). Swapping in DistilBERT is future work.

Inputs follow the ESCI ingestion exactly (same product_text recipe), because the features depend on it.
Some features compare a product with the other candidates for the same query (BM25 rank and gap), so a
request should send all candidate products for a query together; a single product is a group of one.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from searchguard.evaluation.metrics import LABELS
from searchguard.paths import ARTIFACTS

DEFAULT_MODEL_PATH = ARTIFACTS / "serving" / "tfidf_lr_temperature_v1.joblib"
MAX_BULLET_CHARS = 500  # configs/esci_us_small_dev.yaml product_text.max_bullet_chars


def product_text(title: str, brand: str = "", color: str = "", bullets: str = "") -> str:
    """Python copy of the SQL in esci/ingest.py (concat_ws(' | ', ...) skips empty parts)."""
    parts = [title.strip(),
             f"brand: {brand.strip()}" if brand.strip() else "",
             f"color: {color.strip()}" if color.strip() else "",
             bullets.strip()[:MAX_BULLET_CHARS].strip()]
    return " | ".join(p for p in parts if p).strip()


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """rows: dicts with query, product_title and optional product_brand/color/bullets, query_id."""
    df = pd.DataFrame(rows)
    for c in ["product_brand", "product_color", "product_bullets"]:
        if c not in df:
            df[c] = ""
    df = df.fillna({"product_brand": "", "product_color": "", "product_bullets": "", "product_title": ""})
    if "query_id" not in df:
        df["query_id"] = pd.factorize(df["query"])[0]
    df["product_text"] = [product_text(t, b, c, u) for t, b, c, u in
                          zip(df["product_title"], df["product_brand"], df["product_color"], df["product_bullets"])]
    return df


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ServedModel:
    model: object          # searchguard.models.tfidf_lr.TfidfLR
    calibrator: object     # searchguard.calibration.methods.TemperatureScaling
    meta: dict

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "ServedModel":
        b = joblib.load(path)
        meta = dict(b["meta"], sha256=sha256(Path(path)))
        return cls(b["model"], b["calibrator"], meta)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return uncalibrated and calibrated probabilities, label and confidence for each row."""
        raw = self.model.predict_proba(df)
        cal = self.calibrator.transform(raw)
        out = pd.DataFrame({**{f"p_{l}": raw[:, i] for i, l in enumerate(LABELS)},
                            **{f"pcal_{l}": cal[:, i] for i, l in enumerate(LABELS)}}, index=df.index)
        out["label"] = np.array(LABELS)[cal.argmax(1)]
        out["confidence"] = cal.max(1)
        out["relevance_reason"] = relevance_reason(cal)
        return out


def relevance_reason(cal: np.ndarray) -> np.ndarray:
    """Relevance alone never triggers an exclusion (Phases 3-4: it did not pay). It only labels the evidence."""
    p_es = cal[:, 0] + cal[:, 1]
    return np.select([p_es >= 0.5, cal[:, 3] >= 0.5],
                     ["relevance:likely_exact_or_substitute_protect",
                      "relevance:likely_irrelevant_needs_performance_evidence"],
                     default="relevance:uncertain")
