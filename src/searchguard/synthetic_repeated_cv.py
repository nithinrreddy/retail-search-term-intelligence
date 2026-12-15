"""Re-evaluate the historical synthetic benchmark (B0) with repeated, randomised grouped CV.

What stays identical to the original src/modeling.py: data, near-duplicate grouping
(threshold 0.92 on the search term), the four pipelines, class weights and seeds.
What changes: instead of one deterministic GroupKFold split, the evaluation is
repeated over ``n_repeats`` different random assignments of groups to folds, and
every model is compared with the others on the *same* folds.

The spread reported here is fold-assignment variability on a fixed dataset.
It is not a confidence interval for performance on new data.

Writes only to reports/v2/. The original reports/ and models/ are not touched.

Run:  python -m searchguard.synthetic_repeated_cv
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import warnings

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from searchguard.evaluation.grouped_cv import randomized_group_kfold
from searchguard.paths import CONFIGS, ROOT, resolve

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT / "src"))
import modeling as legacy  # noqa: E402  (historical code, imported read-only)
from text_cleaning import clean_text, clean_text_v2  # noqa: E402

LABELS = legacy.LABELS


def pipelines(seed: int) -> dict:
    lr = dict(max_iter=1000, class_weight="balanced", random_state=seed)
    return {
        "BoW + LR": Pipeline([("v", CountVectorizer(ngram_range=(1, 2))), ("c", LogisticRegression(**lr))]),
        "TF-IDF + LR": Pipeline([("v", TfidfVectorizer(ngram_range=(1, 2))), ("c", LogisticRegression(**lr))]),
        "BoW + NB": Pipeline([("v", CountVectorizer(ngram_range=(1, 2))), ("c", MultinomialNB())]),
        "TF-IDF + NB": Pipeline([("v", TfidfVectorizer(ngram_range=(1, 2))), ("c", MultinomialNB())]),
    }


def summarise(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": round(float(v.mean()), 3), "sd": round(float(v.std(ddof=1)), 3),
            "p2_5": round(float(np.percentile(v, 2.5)), 3), "p97_5": round(float(np.percentile(v, 97.5)), 3),
            "min": round(float(v.min()), 3), "max": round(float(v.max()), 3)}


def main(config_path=CONFIGS / "synthetic_v1.yaml") -> dict:
    cfg = yaml.safe_load(open(config_path))
    df = legacy.load_dataset()  # uses the v1 cleaner, exactly as the original
    y = df["relevance_label"].values
    texts = {
        "v1 cleaner (historical)": df["combined_text"].tolist(),
        "v2 cleaner (keeps digits)": (df.search_term + " " + df.product_title + " " + df.category).map(clean_text_v2).tolist(),
    }
    with contextlib.redirect_stdout(io.StringIO()):
        groups = legacy.build_duplicate_groups(df["search_term"].apply(clean_text).tolist(), cfg["duplicate_threshold"])

    rules = [legacy.rule_based_predict(r.search_term, r.product_title, r.category) for r in df.itertuples()]
    rules_f1 = f1_score(y, rules, labels=LABELS, average="macro", zero_division=0)

    per_repeat = []  # one row per (repeat, cleaner, model)
    for rep in range(cfg["n_repeats"]):
        folds = list(randomized_group_kfold(groups, cfg["n_splits"], seed=cfg["seed"] + rep))
        for cleaner, X in texts.items():
            X = np.asarray(X, dtype=object)
            for name, pipe in pipelines(cfg["seed"]).items():
                pred = np.empty(len(y), dtype=object)
                for tr, te in folds:
                    pred[te] = pipe.fit(X[tr], y[tr]).predict(X[te])
                per_repeat.append({"repeat": rep, "cleaner": cleaner, "model": name,
                                   "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
                                   "mcc": matthews_corrcoef(y, pred)})
    res = pd.DataFrame(per_repeat)

    table = []
    for (cleaner, model), g in res.groupby(["cleaner", "model"], sort=False):
        table.append({"cleaner": cleaner, "model": model, "macro_f1": summarise(g.macro_f1),
                      "mcc": summarise(g.mcc), "minus_rules_macro_f1": summarise(g.macro_f1 - rules_f1)})

    # paired comparisons on identical folds
    piv = res.pivot_table(index=["repeat"], columns=["cleaner", "model"], values="macro_f1")
    paired = {
        "BoW+LR minus TF-IDF+LR (v1)": summarise(piv[("v1 cleaner (historical)", "BoW + LR")] - piv[("v1 cleaner (historical)", "TF-IDF + LR")]),
        "BoW+LR v2 minus v1 cleaner": summarise(piv[("v2 cleaner (keeps digits)", "BoW + LR")] - piv[("v1 cleaner (historical)", "BoW + LR")]),
    }
    out = {"config": cfg, "n_rows": int(len(df)), "n_groups": int(len(set(groups))),
           "rules_macro_f1_fold_independent": round(float(rules_f1), 3),
           "models": table, "paired_differences": paired}

    out_dir = resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_repeated_cv.json").write_text(json.dumps(out, indent=2))
    res.to_csv(out_dir / "synthetic_repeated_cv_per_repeat.csv", index=False)
    write_markdown(out, out_dir / "synthetic_repeated_cv.md")
    return out


def write_markdown(out: dict, path) -> None:
    c = out["config"]
    lines = [
        "# Synthetic benchmark (B0): repeated randomised grouped cross-validation",
        "",
        f"Generated by `python -m searchguard.synthetic_repeated_cv`. {out['n_rows']} labelled pairs, "
        f"{out['n_groups']} near-duplicate groups, {c['n_splits']}-fold CV repeated over {c['n_repeats']} "
        "different random group-to-fold assignments (seeds "
        f"{c['seed']} to {c['seed'] + c['n_repeats'] - 1}).",
        "",
        "Ranges show how much each score moves with the fold assignment on this fixed, small, synthetic "
        "dataset. They are not confidence intervals for real-world performance.",
        "",
        f"Rules baseline (no training, so fold-independent): macro F1 {out['rules_macro_f1_fold_independent']}.",
        "",
        "| Cleaner | Model | Macro F1 mean | Macro F1 middle 95% of repeats | MCC mean | Model minus rules, middle 95% |",
        "|---|---|---:|---|---:|---|",
    ]
    for r in out["models"]:
        f, m, d = r["macro_f1"], r["mcc"], r["minus_rules_macro_f1"]
        lines.append(f"| {r['cleaner']} | {r['model']} | {f['mean']} | {f['p2_5']} to {f['p97_5']} | {m['mean']} | {d['p2_5']} to {d['p97_5']} |")
    lines += ["", "## Paired differences (same folds in every repeat)", "",
              "| Comparison | Mean | Middle 95% of repeats |", "|---|---:|---|"]
    for k, v in out["paired_differences"].items():
        lines.append(f"| {k} | {v['mean']} | {v['p2_5']} to {v['p97_5']} |")
    lines += ["", "The historical single-split table is preserved unchanged in `reports/model_comparison.md`."]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    o = main()
    print(open(resolve(o["config"]["output_dir"]) / "synthetic_repeated_cv.md").read())
