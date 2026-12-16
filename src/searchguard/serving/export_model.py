"""Build the served model file from the committed pipeline and check it reproduces Phase 1/3.

    python -m searchguard.serving.export_model

1. Refit TF-IDF + LR on train_fit with the C chosen on dev in Phase 1 (same seed).
2. Check its dev probabilities match the Phase 1 predictions in artifacts/ (reproducibility).
3. Attach the temperature calibrator fitted on calib in Phase 3 (not refitted).
4. Save artifacts/serving/tfidf_lr_temperature_v1.joblib (git-ignored) and
   reports/serving/model_meta.json (committed), including measured latency.
No test data is read.
"""

from __future__ import annotations

import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from searchguard.esci.data import load_config, load_split
from searchguard.evaluation.metrics import LABELS, classification_metrics
from searchguard.models.tfidf_lr import TfidfLR
from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS
from searchguard.run_baselines import run_info
from searchguard.serving.model import DEFAULT_MODEL_PATH, ServedModel, sha256

OUT = REPORTS / "serving"


def latency_ms(sm: ServedModel, df: pd.DataFrame, n: int, repeats: int) -> dict:
    qids = df["query_id"].unique()
    times = []
    for r in range(repeats):
        q = qids[r % len(qids)]
        batch = df[df["query_id"] == q].head(n) if n <= 40 else df.iloc[(r * n) % (len(df) - n):][:n]
        t = time.perf_counter()
        sm.predict(batch)
        times.append((time.perf_counter() - t) * 1000)
    return {"rows": int(n), "repeats": repeats, "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2)}


def main():
    cfg = load_config(CONFIGS / "esci_us_small_dev.yaml")
    C = json.load(open(REPORTS / "esci" / "selected_hyperparameters.json"))["tfidf_lr"]["C"]
    seed = cfg["subset"]["seed"]
    train, dev = load_split(cfg, "train_fit"), load_split(cfg, "dev")
    t = time.time()
    model = TfidfLR(C=C, seed=seed).fit(train)
    fit_s = time.time() - t
    raw = model.predict_proba(dev)
    ref = pd.read_parquet(ARTIFACTS / "esci" / "predictions" / "dev" / "tfidf_lr.parquet")
    ref = dev[["example_id"]].merge(ref, on="example_id", how="left")
    max_diff = float(np.abs(raw - ref[[f"p_{l}" for l in LABELS]].values).max())
    cal = joblib.load(ARTIFACTS / "esci" / "calibration" / "tfidf_lr__temperature.joblib")
    meta = {"model_version": "tfidf_lr_temperature_v1", "model": "TF-IDF + logistic regression", "C": C, "seed": seed,
            "calibrator": "temperature scaling fitted on calib (Phase 3)", "temperature": round(float(cal.T), 4),
            "trained_on": f"train_fit ({len(train):,} pairs)", "labels": LABELS,
            "python": platform.python_version(), "scikit_learn": sklearn.__version__}
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "calibrator": cal, "meta": meta}, DEFAULT_MODEL_PATH, compress=3)
    sm = ServedModel.load(DEFAULT_MODEL_PATH)
    pred = sm.predict(dev)
    dev_f1 = classification_metrics(dev["esci_label"].values, pred["label"].values)["macro_f1"]
    # the same dev pairs sent one product at a time (each its own group): BM25 rank/gap features lose their context
    alone = sm.predict(dev.assign(query_id=np.arange(len(dev))))
    alone_f1 = classification_metrics(dev["esci_label"].values, alone["label"].values)["macro_f1"]
    res = {**meta, "file": str(DEFAULT_MODEL_PATH.relative_to(ARTIFACTS.parent)), "sha256": sha256(DEFAULT_MODEL_PATH),
           "size_mb": round(DEFAULT_MODEL_PATH.stat().st_size / 1e6, 1), "fit_seconds": round(fit_s, 1),
           "reproducibility": {"max_abs_diff_vs_phase1_dev_probabilities": max_diff, "passed": max_diff < 1e-6},
           "dev_macro_f1_calibrated_argmax": round(float(dev_f1), 4),
           "dev_macro_f1_if_each_product_sent_alone": round(float(alone_f1), 4),
           "latency_cpu_model_only": [latency_ms(sm, dev, 1, 200), latency_ms(sm, dev, 20, 100), latency_ms(sm, dev, 1000, 10)],
           "run": run_info(cfg)}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "model_meta.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "run"}, indent=2))
    if not res["reproducibility"]["passed"]:
        raise SystemExit("served model does not reproduce the Phase 1 dev predictions")


if __name__ == "__main__":
    main()
