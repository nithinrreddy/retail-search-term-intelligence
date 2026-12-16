"""Phase 0 audit: regenerate every number quoted in docs/phase0_audit.md.

Read-only with respect to the historical benchmark. This script never writes to
data/, models/ or the existing files in reports/. All output goes to
reports/phase0/ (audit_results.json and audit_summary.md).

Run from the project root:
    python audit/phase0_audit.py

Why a script instead of notebook cells: every claim in the audit must be
re-checkable by someone else with one command, on the same data, with the
same seeds.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import tempfile
import warnings
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
OUT = REPORTS / "phase0"
LABELS = ["relevant", "uncertain", "unrelated"]
SEED = 42
N_FOLD_ASSIGNMENTS = 50
N_BOOTSTRAP = 5000


# ---------------------------------------------------------------------------
# Import the project's own code without triggering the import-time NLTK
# download crash (finding F2). The training and evaluation code only uses
# clean_text(), which needs no NLTK resource, so an empty stand-in stopwords
# file cannot change any result. We only add it if the real corpus is missing.
# ---------------------------------------------------------------------------
def import_project_code():
    import nltk

    stub_used = False
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        stub = Path(tempfile.mkdtemp()) / "corpora" / "stopwords"
        stub.mkdir(parents=True)
        (stub / "english").write_text("")
        nltk.data.path.insert(0, str(stub.parents[1]))
        nltk.download = lambda *a, **k: False  # avoid network calls during the audit
        stub_used = True

    sys.path.insert(0, str(ROOT / "src"))
    import modeling  # noqa: E402
    import text_cleaning  # noqa: E402

    return modeling, text_cleaning, stub_used


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro_f1(y, p):
    return float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def bow_lr():
    # identical to the configuration modeling.py selects as its best model
    return Pipeline([
        ("vectorizer", CountVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])


def main() -> dict:
    modeling, tc, stub_used = import_project_code()
    clean_text = tc.clean_text
    OUT.mkdir(parents=True, exist_ok=True)
    R: dict = {}

    # 0. Environment and input fingerprints ---------------------------------
    R["environment"] = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "nltk_stopwords_stub_used": stub_used,
    }
    R["input_sha256"] = {p.name: sha256(p) for p in sorted(DATA.glob("*.csv"))}

    df = modeling.load_dataset()
    y = df["relevance_label"].to_numpy(dtype=object)  # plain array: Arrow-backed strings break sklearn indexing
    X = df["combined_text"].tolist()
    search_clean = df["search_term"].apply(clean_text).tolist()

    # 1. Reproduce the committed cross-validation table ----------------------
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        groups = modeling.build_duplicate_groups(search_clean)
    rules_pred = [modeling.rule_based_predict(r.search_term, r.product_title, r.category)
                  for r in df.itertuples()]
    cv_pred = cross_val_predict(bow_lr(), X, y, cv=GroupKFold(n_splits=5), groups=groups)
    committed_cv = pd.read_csv(REPORTS / "model_comparison.csv").set_index("model")
    R["reproduction_cv"] = {
        "n_rows": int(len(df)),
        "n_duplicate_groups": int(len(set(groups))),
        "rules_macro_f1": {"reproduced": round(macro_f1(y, rules_pred), 3),
                           "committed": float(committed_cv.loc["Rules baseline", "f1_macro"])},
        "bow_lr_macro_f1": {"reproduced": round(macro_f1(y, cv_pred), 3),
                            "committed": float(committed_cv.loc["BoW + Logistic Regression", "f1_macro"])},
        "bow_lr_mcc": {"reproduced": round(float(matthews_corrcoef(y, cv_pred)), 3),
                       "committed": float(committed_cv.loc["BoW + Logistic Regression", "mcc"])},
    }

    # 2. Reproduce the committed holdout table (refit in memory; models/ untouched)
    final = bow_lr().fit(X, y)
    committed_h = pd.read_csv(REPORTS / "holdout_evaluation.csv").set_index("model")
    holdouts = {}
    boot = {}
    rng = np.random.default_rng(SEED)
    for name, fn in [("representative", "holdout_representative.csv"), ("challenge", "holdout_challenge.csv")]:
        h = pd.read_csv(DATA / fn)
        hx = (h.search_term + " " + h.product_title + " " + h.category).map(clean_text).tolist()
        hy = h["relevance_label"].to_numpy(dtype=object)
        ml = final.predict(hx)
        ru = np.array([modeling.rule_based_predict(r.search_term, r.product_title, r.category)
                       for r in h.itertuples()])
        holdouts[name] = {
            "n_rows": int(len(h)),
            "label_counts": h["relevance_label"].value_counts().to_dict(),
            "rules_macro_f1": {"reproduced": round(macro_f1(hy, ru), 3),
                               "committed": float(committed_h.loc[f"[{name}] Rules baseline", "f1_macro"])},
            "bow_lr_macro_f1": {"reproduced": round(macro_f1(hy, ml), 3),
                                "committed": float(committed_h.loc[f"[{name}] ML model (BoW + Logistic Regression)", "f1_macro"])},
        }
        # 3. Row-level bootstrap: is the ML-minus-rules gap bigger than sampling noise?
        n = len(hy)
        diffs, mls = [], []
        for _ in range(N_BOOTSTRAP):
            i = rng.integers(0, n, n)
            m_ = macro_f1(hy[i], ml[i])
            mls.append(m_)
            diffs.append(m_ - macro_f1(hy[i], ru[i]))
        d = np.array(diffs)
        boot[name] = {
            "ml_macro_f1_95ci": [round(float(np.percentile(mls, 2.5)), 3), round(float(np.percentile(mls, 97.5)), 3)],
            "ml_minus_rules": round(macro_f1(hy, ml) - macro_f1(hy, ru), 3),
            "ml_minus_rules_95ci": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)],
            "share_of_resamples_diff_le_0": round(float(np.mean(d <= 0)), 3),
        }
    R["reproduction_holdout"] = holdouts
    R["holdout_bootstrap"] = {"n_resamples": N_BOOTSTRAP, "unit": "row (each row is a unique query-product pair)", **boot}

    # 4. How much does the CV score depend on the arbitrary fold assignment?
    try:
        scores = []
        for s in range(N_FOLD_ASSIGNMENTS):
            cv = GroupKFold(n_splits=5, shuffle=True, random_state=s)
            scores.append(macro_f1(y, cross_val_predict(bow_lr(), X, y, cv=cv, groups=groups)))
        s = np.array(scores)
        R["fold_assignment_sensitivity"] = {
            "n_assignments": N_FOLD_ASSIGNMENTS,
            "bow_lr_macro_f1_mean": round(float(s.mean()), 3),
            "sd": round(float(s.std(ddof=1)), 3),
            "min": round(float(s.min()), 3),
            "p2_5": round(float(np.percentile(s, 2.5)), 3),
            "p97_5": round(float(np.percentile(s, 97.5)), 3),
            "max": round(float(s.max()), 3),
            "share_ge_committed": round(float(np.mean(s >= R["reproduction_cv"]["bow_lr_macro_f1"]["committed"])), 3),
        }
    except TypeError:
        R["fold_assignment_sensitivity"] = "skipped: GroupKFold(shuffle=...) needs scikit-learn >= 1.6"

    # 4b. How much does the arbitrary near-duplicate threshold move the score?
    sweep = {}
    for th in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 1.00]:
        with contextlib.redirect_stdout(io.StringIO()):
            g = modeling.build_duplicate_groups(search_clean, th)
        p = cross_val_predict(bow_lr(), X, y, cv=GroupKFold(n_splits=5), groups=g)
        sweep[f"{th:.2f}"] = {"n_groups": int(len(set(g))), "bow_lr_macro_f1": round(macro_f1(y, p), 3)}
    R["duplicate_threshold_sensitivity"] = sweep

    # 5. Product-disjoint generalisation (train on 5 products, test on the 6th)
    prod_pred = cross_val_predict(bow_lr(), X, y, cv=GroupKFold(n_splits=6), groups=df["product_id"].to_numpy(dtype=object))
    R["unseen_product_cv"] = {"bow_lr_macro_f1": round(macro_f1(y, prod_pred), 3),
                              "bow_lr_mcc": round(float(matthews_corrcoef(y, prod_pred)), 3),
                              "predicted_label_counts": pd.Series(prod_pred).value_counts().to_dict()}

    # 6. Target leakage: do simulated ad metrics alone reveal the label?
    import data_quality as dq

    with contextlib.redirect_stdout(io.StringIO()):
        terms = dq.add_metrics(dq.clean_terms(pd.read_csv(DATA / "search_terms.csv")))
    labels = pd.read_csv(DATA / "search_term_labels.csv")
    m = terms.merge(labels, on=["product_id", "search_term"], how="inner")
    feats = m[["ctr", "cvr", "cpc"]].values
    feats = (feats - feats.mean(0)) / feats.std(0)
    leak_pred = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), feats,
                                  m["relevance_label"].to_numpy(dtype=object),
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0))
    R["metric_label_leakage"] = {
        "macro_f1_from_ctr_cvr_cpc_only": round(macro_f1(m["relevance_label"].to_numpy(dtype=object), leak_pred), 3),
        "ctr_range_by_label": {k: [round(float(v.min()), 3), round(float(v.max()), 3)]
                               for k, v in m.groupby("relevance_label")["ctr"]},
    }

    # 7. Text cleaning removes digits that encode product attributes
    all_queries = pd.concat([labels["search_term"],
                             pd.read_csv(DATA / "holdout_representative.csv")["search_term"],
                             pd.read_csv(DATA / "holdout_challenge.csv")["search_term"]])
    with_digits = all_queries[all_queries.str.contains(r"\d")]
    R["numeric_stripping"] = {
        "examples": {s: clean_text(s) for s in ["ProBlend 900W Blender", "Glow Vitamin C Serum 30ml",
                                                 "gaming chair under 200", "hiking boots size 11"]},
        "queries_with_digits": int(len(with_digits)),
        "queries_total": int(len(all_queries)),
        "product_titles_with_digits": pd.read_csv(DATA / "products.csv")["product_title"]
        .loc[lambda s: s.str.contains(r"\d")].tolist(),
    }

    # 8. Missing sales imputed as zero; undefined ratios stored as zero
    raw = pd.read_csv(DATA / "search_terms.csv")
    miss = raw[raw["attributed_sales"].isna()]
    R["missing_sales"] = {
        "rows_missing_sales": int(len(miss)),
        "rows_missing_sales_with_orders_gt_0": int((miss["orders"] > 0).sum()),
        "orders_in_those_rows": int(miss["orders"].sum()),
        "detail": miss[["search_term", "clicks", "orders"]].to_dict("records"),
    }
    zero = terms[terms["impressions"] == 0]
    R["undefined_ratios"] = {
        "zero_impression_rows": int(len(zero)),
        "their_ctr_cvr_cpc_roas_as_stored": zero[["ctr", "cvr", "cpc", "roas"]].iloc[0].round(3).tolist() if len(zero) else None,
    }

    # 9. Documentation and dependency hygiene
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                     for p in list((ROOT / "src").glob("*.py")) + list((ROOT / "docs").glob("*.md"))
                     + list(REPORTS.glob("*.md")))
    referenced = sorted(set(re.findall(r"docs/[A-Za-z0-9_\-]+\.md", text)))
    R["documentation"] = {
        "readme_exists": (ROOT / "README.md").exists(),
        "referenced_docs": {r: (ROOT / r).exists() for r in referenced},
        "tests_folder_exists": (ROOT / "tests").exists(),
    }
    req = (ROOT / "legacy" / "requirements_original_utf16.txt").read_bytes()  # the file as originally received
    R["requirements"] = {
        "encoding": "utf-16-le with BOM" if req[:2] == b"\xff\xfe" else "utf-8 or other",
        "crlf_line_endings": b"\r\n" in req or b"\r\x00\n\x00" in req,
        "pins_scikit_learn": re.search(r"scikit-learn==([\d.]+)", req.decode("utf-16" if req[:2] == b"\xff\xfe" else "utf-8")).group(1),
    }
    try:
        import joblib

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            joblib.load(ROOT / "models" / "best_model.joblib")
        versions = sorted({m_.group(1) for x in w for m_ in [re.search(r"from version ([\d.]+)", str(x.message))] if m_})
        R["committed_model_trained_with_scikit_learn"] = versions or ["same as current environment"]
    except Exception as e:  # pragma: no cover
        R["committed_model_trained_with_scikit_learn"] = f"could not load: {e}"

    (OUT / "audit_results.json").write_text(json.dumps(R, indent=2, default=str))
    write_summary(R)
    return R


def write_summary(R: dict) -> None:
    cv, ho, fs = R["reproduction_cv"], R["reproduction_holdout"], R["fold_assignment_sensitivity"]

    def status(d):
        return "reproduced" if abs(d["reproduced"] - d["committed"]) < 0.0005 else "NOT reproduced"

    lines = [
        "# Phase 0 audit results (generated by audit/phase0_audit.py)",
        "",
        f"Environment: Python {R['environment']['python']}, scikit-learn {R['environment']['scikit_learn']}, "
        f"pandas {R['environment']['pandas']}, numpy {R['environment']['numpy']}.",
        "",
        "| Evaluation | Model | Committed macro F1 | Reproduced | Status |",
        "|---|---|---:|---:|---|",
        f"| Grouped 5-fold CV | Rules | {cv['rules_macro_f1']['committed']} | {cv['rules_macro_f1']['reproduced']} | {status(cv['rules_macro_f1'])} |",
        f"| Grouped 5-fold CV | BoW + LR | {cv['bow_lr_macro_f1']['committed']} | {cv['bow_lr_macro_f1']['reproduced']} | {status(cv['bow_lr_macro_f1'])} |",
    ]
    for k in ["representative", "challenge"]:
        for model, key in [("Rules", "rules_macro_f1"), ("BoW + LR", "bow_lr_macro_f1")]:
            d = ho[k][key]
            lines.append(f"| {k.title()} holdout (n={ho[k]['n_rows']}) | {model} | {d['committed']} | {d['reproduced']} | {status(d)} |")
    lines += ["", "## Fold-assignment sensitivity (BoW + LR, grouped 5-fold)", ""]
    lines.append(json.dumps(fs) if isinstance(fs, str) else
                 f"{fs['n_assignments']} random assignments: mean {fs['bow_lr_macro_f1_mean']}, sd {fs['sd']}, "
                 f"range {fs['min']} to {fs['max']}, middle 95% {fs['p2_5']} to {fs['p97_5']}; "
                 f"share at or above the committed value: {fs['share_ge_committed']}.")
    lines += ["", "Full details: audit_results.json", ""]
    (OUT / "audit_summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    results = main()
    print((OUT / "audit_summary.md").read_text())
    print(json.dumps({k: results[k] for k in ["unseen_product_cv", "metric_label_leakage", "missing_sales",
                                              "holdout_bootstrap", "documentation", "requirements",
                                              "committed_model_trained_with_scikit_learn"]}, indent=1, default=str))
