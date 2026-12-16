"""Phase 2: train and evaluate the neural relevance models.

Development (Part A of the Colab notebook):
    python -m searchguard.run_neural --model bi_encoder
    python -m searchguard.run_neural --model cross_encoder
  - trains on train_fit, selects on dev (C for the bi-encoder, best epoch for the cross-encoder)
  - saves the model to artifacts/esci/models/<model>/ and dev predictions to
    artifacts/esci/predictions/dev/<model>.parquet
  - writes reports/esci/neural/<model>_dev.json

Final evaluation (Part B, run once, only after the dev results were reviewed):
    python -m searchguard.run_neural --model bi_encoder --final-eval
    python -m searchguard.run_neural --model cross_encoder --final-eval
  - loads the saved model (no retraining), predicts the locked test split,
    writes predictions + reports/esci/neural/<model>_test_locked.json, appends to the run registry

Then build the comparison tables (CPU, minutes):
    python -m searchguard.compare_models --eval dev
    python -m searchguard.compare_models --eval test_locked
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from searchguard.esci.data import load_config, load_split
from searchguard.evaluation.metrics import LABELS, classification_metrics, expected_gain
from searchguard.paths import ARTIFACTS, CONFIGS, REPORTS, resolve
from searchguard.run_baselines import run_info

OUT = REPORTS / "esci" / "neural"
REGISTRY = REPORTS / "esci" / "run_registry.jsonl"


def pick_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def device_info(device) -> dict:
    import torch

    d = {"device": device.type, "torch": torch.__version__, "cpu_count": os.cpu_count(), "machine": platform.machine()}
    if device.type == "cuda":
        d["gpu"] = torch.cuda.get_device_name(0)
    try:
        import sentence_transformers
        import transformers

        d["transformers"] = transformers.__version__
        d["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:
        pass
    return d


def save_predictions(eval_name: str, model_key: str, df: pd.DataFrame, probs: np.ndarray, gains: dict, extra=None):
    pdir = ARTIFACTS / "esci" / "predictions" / eval_name
    pdir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"example_id": df["example_id"].values, "pred": np.array(LABELS)[probs.argmax(1)],
                        "rank_score": expected_gain(probs, gains),
                        **{f"p_{l}": probs[:, i] for i, l in enumerate(LABELS)}})
    for k, v in (extra or {}).items():
        out[k] = v
    out.to_parquet(pdir / f"{model_key}.parquet", index=False)
    return pdir / f"{model_key}.parquet"


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def latency_bi(cache, clf, df, n_single=100) -> dict:
    """Per pair: encode query + product, then classify (no embedding cache: a fresh pair)."""
    from searchguard.models.bi_encoder import pair_features  # noqa: F401

    s = df.sample(min(n_single, len(df)), random_state=0)
    times = []
    for q, p in zip(s["query"], s["product_text"]):
        t = time.perf_counter()
        v = cache.model.encode([q, p], convert_to_numpy=True, normalize_embeddings=True)
        clf.predict_proba(v[:1], v[1:])
        times.append(time.perf_counter() - t)
    b = df.sample(min(1000, len(df)), random_state=1)
    t = time.perf_counter()
    qv = cache.model.encode(b["query"].tolist(), batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
    pv = cache.model.encode(b["product_text"].tolist(), batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
    clf.predict_proba(qv, pv)
    per = (time.perf_counter() - t) / len(b)
    return {"single_pair_ms_median": round(1000 * float(np.median(times)), 3),
            "single_pair_ms_p95": round(1000 * float(np.percentile(times, 95)), 3),
            "batch_1000_ms_per_pair": round(1000 * per, 4)}


def latency_cross(model, tok, df, cfg, device, n_single=100) -> dict:
    from searchguard.models.cross_encoder import predict_proba

    s = df.sample(min(n_single, len(df)), random_state=0)
    times = []
    for q, p in zip(s["query"], s["product_text"]):
        t = time.perf_counter()
        predict_proba(model, tok, [q], [p], cfg["max_length"], 1, device)
        times.append(time.perf_counter() - t)
    b = df.sample(min(1000, len(df)), random_state=1)
    t = time.perf_counter()
    predict_proba(model, tok, b["query"].tolist(), b["product_text"].tolist(), cfg["max_length"], cfg["eval_batch_size"], device)
    per = (time.perf_counter() - t) / len(b)
    return {"single_pair_ms_median": round(1000 * float(np.median(times)), 3),
            "single_pair_ms_p95": round(1000 * float(np.percentile(times, 95)), 3),
            "batch_1000_ms_per_pair": round(1000 * per, 4)}


def sample_queries(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    q = df["query_id"].drop_duplicates().sample(n, random_state=seed)
    return df[df["query_id"].isin(set(q))]


def check_registry(kind: str, info: dict, repeat_reason):
    previous = [json.loads(l) for l in REGISTRY.read_text().splitlines()] if REGISTRY.exists() else []
    if any(r["kind"] == kind and r["data_fingerprint"] == info["data_fingerprint"] for r in previous) and not repeat_reason:
        raise SystemExit(f"A '{kind}' run already exists for this data. Re-running needs --repeat-reason (logged).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bi_encoder", "cross_encoder"])
    ap.add_argument("--config", default=str(CONFIGS / "neural_v1.yaml"))
    ap.add_argument("--final-eval", action="store_true")
    ap.add_argument("--repeat-reason", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--predict-calib", action="store_true",
                    help="load the saved model and predict the calib split (for Phase 3 calibration); no training")
    a = ap.parse_args()
    if a.predict_calib and a.final_eval:
        raise SystemExit("--predict-calib and --final-eval are separate steps")

    ncfg = yaml.safe_load(open(a.config))
    cfg = load_config(resolve(ncfg["data_config"]))
    gains = cfg["evaluation"]["gains_primary"]
    seed = ncfg["seed"]
    device = pick_device(a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    info = {**run_info(cfg), **device_info(device), "config": ncfg}
    model_dir = ARTIFACTS / "esci" / "models" / a.model
    print(f"device: {info.get('gpu', device.type)}")

    if a.predict_calib:
        calib = load_split(cfg, "calib")
        t0 = time.time()
        if a.model == "bi_encoder":
            from searchguard.models.bi_encoder import EmbeddingCache

            mc = ncfg["bi_encoder"]
            saved = joblib.load(model_dir / "classifier.joblib")
            cache = EmbeddingCache(saved["encoder"], saved["max_seq_length"], mc["encode_batch_size"], str(device),
                                   ARTIFACTS / "esci" / "embeddings")
            qc, pc = cache.encode(calib["query"].tolist()), cache.encode(calib["product_text"].tolist())
            probs = saved["classifier"].predict_proba(qc, pc)
            save_predictions("calib", a.model, calib, probs, gains, {"cosine": (qc * pc).sum(1)})
        else:
            from searchguard.models import cross_encoder as ce

            mc = ncfg["cross_encoder"]
            model, tok = ce.load(model_dir, device)
            probs = ce.predict_proba(model, tok, calib["query"].tolist(), calib["product_text"].tolist(),
                                     mc["max_length"], mc["eval_batch_size"], device)
            save_predictions("calib", a.model, calib, probs, gains)
        res = {"model": a.model, "eval_set": "calib", "pairs": int(len(calib)),
               "predict_seconds": round(time.time() - t0, 1), "run": info}
        json.dump(res, open(OUT / f"{a.model}_calib.json", "w"), indent=2)
        print(json.dumps({k: v for k, v in res.items() if k != "run"}, indent=1))
        return

    if a.model == "bi_encoder":
        from searchguard.models.bi_encoder import BiEncoderClassifier, EmbeddingCache

        mc = ncfg["bi_encoder"]
        cache = EmbeddingCache(mc["model_name"], mc["max_seq_length"], mc["encode_batch_size"], str(device),
                               ARTIFACTS / "esci" / "embeddings")
        if not a.final_eval:
            train, dev = load_split(cfg, "train_fit"), load_split(cfg, "dev")
            t0 = time.time()
            qt, pt = cache.encode(train["query"].tolist()), cache.encode(train["product_text"].tolist())
            qd, pd_ = cache.encode(dev["query"].tolist()), cache.encode(dev["product_text"].tolist())
            encode_s = time.time() - t0
            grid = {}
            for C in mc["C_grid"]:
                m = BiEncoderClassifier(C, seed).fit(qt, pt, train["esci_label"].values)
                grid[C] = classification_metrics(dev["esci_label"].values,
                                                 np.array(LABELS)[m.predict_proba(qd, pd_).argmax(1)])["macro_f1"]
                print(f"  C={C}: dev macro F1 {grid[C]:.4f}")
            best_C = max(grid, key=grid.get)
            t0 = time.time()
            clf = BiEncoderClassifier(best_C, seed).fit(qt, pt, train["esci_label"].values)
            fit_s = time.time() - t0
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"classifier": clf, "encoder": mc["model_name"], "max_seq_length": mc["max_seq_length"],
                         "C": best_C}, model_dir / "classifier.joblib")
            probs = clf.predict_proba(qd, pd_)
            save_predictions("dev", "bi_encoder", dev, probs, gains, {"cosine": (qd * pd_).sum(1)})
            res = {"model": "Sentence embeddings + LR", "eval_set": "dev", "C_grid_dev_macro_f1": grid, "C": best_C,
                   "dev_macro_f1": round(grid[best_C], 4), "encode_seconds_train_and_dev": round(encode_s, 1),
                   "classifier_fit_seconds": round(fit_s, 1), "train_pairs": int(len(train)),
                   "latency": latency_bi(cache, clf, dev),
                   "classifier_size_bytes": (model_dir / "classifier.joblib").stat().st_size,
                   "encoder_parameters": int(sum(p.numel() for p in cache.model.parameters())), "run": info}
            json.dump(res, open(OUT / "bi_encoder_dev.json", "w"), indent=2)
        else:
            check_registry("final_eval_bi_encoder", info, a.repeat_reason)
            saved = joblib.load(model_dir / "classifier.joblib")
            test = load_split(cfg, "test", final_eval=True)
            t0 = time.time()
            qx, px = cache.encode(test["query"].tolist()), cache.encode(test["product_text"].tolist())
            probs = saved["classifier"].predict_proba(qx, px)
            save_predictions("test_locked", "bi_encoder", test, probs, gains, {"cosine": (qx * px).sum(1)})
            res = {"model": "Sentence embeddings + LR", "eval_set": "test_locked", "C": saved["C"],
                   "predict_seconds": round(time.time() - t0, 1), "run": info}
            json.dump(res, open(OUT / "bi_encoder_test_locked.json", "w"), indent=2)
            with open(REGISTRY, "a") as f:
                f.write(json.dumps({"kind": "final_eval_bi_encoder", **{k: info[k] for k in
                                    ["git_commit", "git_dirty", "data_fingerprint", "utc", "device"]},
                                    "repeat_reason": a.repeat_reason}) + "\n")

    else:
        from searchguard.models import cross_encoder as ce

        mc = ncfg["cross_encoder"]
        if not a.final_eval:
            train, dev = load_split(cfg, "train_fit"), load_split(cfg, "dev")
            sampled = None
            if device.type == "cpu" and mc["max_train_queries_cpu"]:
                n = min(mc["max_train_queries_cpu"], train["query_id"].nunique())
                train = sample_queries(train, n, seed)
                sampled = n
                print(f"CPU only: training on a sample of {n} queries ({len(train):,} pairs); reported as such")
            model_dir.mkdir(parents=True, exist_ok=True)
            log = ce.train(train, dev, mc, seed, device, model_dir)
            model, tok = ce.load(model_dir, device)
            probs = ce.predict_proba(model, tok, dev["query"].tolist(), dev["product_text"].tolist(),
                                     mc["max_length"], mc["eval_batch_size"], device)
            save_predictions("dev", "cross_encoder", dev, probs, gains)
            res = {"model": "DistilBERT cross-encoder", "eval_set": "dev", **log,
                   "trained_on_cpu_sample_of_queries": sampled,
                   "dev_macro_f1_check": round(classification_metrics(dev["esci_label"].values,
                                                                      np.array(LABELS)[probs.argmax(1)])["macro_f1"], 4),
                   "latency": latency_cross(model, tok, dev, mc, device),
                   "model_size_bytes": dir_size(model_dir),
                   "parameters": int(sum(p.numel() for p in model.parameters())), "run": info}
            json.dump(res, open(OUT / "cross_encoder_dev.json", "w"), indent=2)
        else:
            check_registry("final_eval_cross_encoder", info, a.repeat_reason)
            model, tok = ce.load(model_dir, device)
            test = load_split(cfg, "test", final_eval=True)
            t0 = time.time()
            probs = ce.predict_proba(model, tok, test["query"].tolist(), test["product_text"].tolist(),
                                     mc["max_length"], mc["eval_batch_size"], device)
            save_predictions("test_locked", "cross_encoder", test, probs, gains)
            res = {"model": "DistilBERT cross-encoder", "eval_set": "test_locked",
                   "predict_seconds": round(time.time() - t0, 1), "run": info}
            json.dump(res, open(OUT / "cross_encoder_test_locked.json", "w"), indent=2)
            with open(REGISTRY, "a") as f:
                f.write(json.dumps({"kind": "final_eval_cross_encoder", **{k: info[k] for k in
                                    ["git_commit", "git_dirty", "data_fingerprint", "utc", "device"]},
                                    "repeat_reason": a.repeat_reason}) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "run"}, indent=1, default=str))


if __name__ == "__main__":
    main()
