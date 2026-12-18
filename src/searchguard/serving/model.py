"""The served relevance models, both with their Phase 3 temperature calibrators.

- DistilBERT cross-encoder (Phase 2): the most accurate model (locked-test macro F1 0.464). Needs the
  fine-tuned checkpoint folder (trained on Colab, not in git) and torch; runs on CPU for a handful of products.
- TF-IDF + LR (Phase 1): locked-test macro F1 0.369; needs only scikit-learn and a 3.6 MB file.
configs/serving.yaml picks one (default: DistilBERT when its folder is present).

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
import yaml

from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS, resolve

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


def _test_macro_f1(key: str) -> float | None:
    """Locked-test macro F1 from the committed results summary (shipped in Docker and the Space too)."""
    try:
        import json
        r = json.load(open(REPORTS / "results_summary.json"))
        return round(float(next(m["macro_f1"]["point"] for m in r["models"] if m["key"] == key)), 3)
    except (OSError, StopIteration, KeyError, ValueError):
        return None


class DistilBertServed:
    """Same interface as ServedModel.predict, backed by the fine-tuned DistilBERT checkpoint."""

    def __init__(self, model_dir: Path | str, temperature: float, max_length: int, batch_size: int):
        import torch

        from searchguard.calibration.methods import TemperatureScaling
        from searchguard.models import cross_encoder

        d = Path(model_dir)
        missing = [f for f in ["config.json", "tokenizer_config.json"] if not (d / f).exists()]
        if not any((d / f).exists() for f in ["model.safetensors", "pytorch_model.bin"]):
            missing.append("model.safetensors")
        if not any((d / f).exists() for f in ["tokenizer.json", "vocab.txt"]):
            missing.append("tokenizer.json")
        if missing:
            raise FileNotFoundError(f"DistilBERT checkpoint in {d} is missing: {', '.join(missing)}")
        self._ce, self._torch = cross_encoder, torch
        self.device = torch.device("cpu")
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.model, self.tok = cross_encoder.load(str(model_dir), self.device)
        # Self-test: the uncased model was trained on lowercased text. If the tokenizer stopped lowercasing
        # (e.g. a tokenizer built from vocab_file under transformers 5), every capitalised word would become [UNK].
        if self.tok("Red Onions")["input_ids"] != self.tok("red onions")["input_ids"]:
            raise RuntimeError("tokenizer does not lowercase input; the uncased DistilBERT checkpoint would be fed wrong tokens")
        self.calibrator = TemperatureScaling()
        self.calibrator.T = float(temperature)
        self.max_length, self.batch_size = max_length, batch_size
        weights = next((Path(model_dir) / f for f in ["model.safetensors", "pytorch_model.bin"]
                        if (Path(model_dir) / f).exists()), None)
        self.meta = {"model_version": "distilbert_temperature_v1",
                     "model_name": "DistilBERT cross-encoder (fine-tuned on ESCI)",
                     "temperature": round(float(temperature), 4),
                     "test_macro_f1": _test_macro_f1("cross_encoder"),
                     "sha256": sha256(weights) if weights else "unknown"}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        with self._torch.inference_mode():
            raw = self._ce.predict_proba(self.model, self.tok, df["query"].tolist(), df["product_text"].tolist(),
                                         self.max_length, self.batch_size, self.device)
        cal = self.calibrator.transform(raw)
        out = pd.DataFrame({**{f"p_{l}": raw[:, i] for i, l in enumerate(LABELS)},
                            **{f"pcal_{l}": cal[:, i] for i, l in enumerate(LABELS)}}, index=df.index)
        out["label"] = np.array(LABELS)[cal.argmax(1)]
        out["confidence"] = cal.max(1)
        out["relevance_reason"] = relevance_reason(cal)
        return out


BACKENDS = ("distilbert", "tfidf")


def _settings():
    import os

    cfg = yaml.safe_load(open(CONFIGS / "serving.yaml"))
    d = cfg["distilbert"]
    return {"default": os.environ.get("SEARCHGUARD_BACKEND", cfg["backend"]),
            "tfidf_path": Path(os.environ.get("SEARCHGUARD_MODEL", str(resolve(cfg["tfidf"]["path"])))),
            "distilbert_dir": Path(os.environ.get("SEARCHGUARD_DISTILBERT_DIR", str(resolve(d["dir"])))),
            "distilbert": d}


def available_backends() -> list[str]:
    """Models that can be loaded here, best first (checked without loading them)."""
    st, out = _settings(), []
    if (st["distilbert_dir"] / "config.json").exists():
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            out.append("distilbert")
        except ImportError:
            pass
    if st["tfidf_path"].exists():
        out.append("tfidf")
    return out


def default_backend() -> str:
    """configs/serving.yaml (or env SEARCHGUARD_BACKEND): auto = the best available model."""
    want = _settings()["default"]
    if want != "auto":
        return want
    avail = available_backends()
    return avail[0] if avail else "tfidf"


def load_served(backend: str | None = None):
    """Load one model: distilbert | tfidf | auto (env SEARCHGUARD_MODEL overrides the TF-IDF file,
    SEARCHGUARD_DISTILBERT_DIR the DistilBERT folder)."""
    st = _settings()
    backend = backend or st["default"]
    if backend == "auto":
        avail = available_backends()
        backend = avail[0] if avail else "tfidf"
    if backend == "distilbert":
        d = st["distilbert"]
        return DistilBertServed(st["distilbert_dir"], d["temperature"], d["max_length"], d["batch_size"])
    if backend != "tfidf":
        raise ValueError(f"unknown model {backend!r}; choose one of {BACKENDS}")
    m = ServedModel.load(st["tfidf_path"])
    m.meta.setdefault("model_name", "TF-IDF + logistic regression")
    m.meta.setdefault("test_macro_f1", _test_macro_f1("tfidf_lr"))
    return m
