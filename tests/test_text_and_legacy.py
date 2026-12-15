"""Text cleaning, lazy NLTK loading, and reproduction of the historical synthetic benchmark."""

import importlib
import sys

import numpy as np
import pandas as pd
import pytest

from searchguard.paths import ROOT

sys.path.insert(0, str(ROOT / "src"))


def test_v1_cleaner_unchanged():
    from text_cleaning import clean_text
    assert clean_text("ProBlend 900W Blender") == "problend w blender"  # historical behaviour, kept on purpose
    assert clean_text(None) == ""


@pytest.mark.parametrize("raw,expected", [
    ("ProBlend 900W Blender", "problend 900w blender"),
    ("ProBlend 900 W Blender", "problend 900w blender"),
    ("Glow Vitamin C Serum 30ml", "glow vitamin c serum 30ml"),
    ("hiking boots size 11", "hiking boots size 11"),
    ("AA batteries 2.5 v, 24 pack", "aa batteries 2.5v 24pack"),
    ("  Ｆｕｌｌ-width  TEXT ", "full width text"),
])
def test_v2_cleaner_keeps_numbers_and_units(raw, expected):
    from searchguard.text import clean_text_v2
    assert clean_text_v2(raw) == expected


def test_import_does_not_touch_network(monkeypatch):
    import nltk

    def boom(*a, **k):
        raise AssertionError("nltk.download called at import time")

    monkeypatch.setattr(nltk, "download", boom)
    sys.modules.pop("text_cleaning", None)
    importlib.import_module("text_cleaning")


def _holdout_scores():
    import modeling as legacy
    from text_cleaning import clean_text
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import Pipeline

    df = legacy.load_dataset()
    pipe = Pipeline([("vectorizer", CountVectorizer(ngram_range=(1, 2))),
                     ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])
    pipe.fit(df["combined_text"].tolist(), df["relevance_label"].values)
    out = {}
    for name in ["representative", "challenge"]:
        h = pd.read_csv(ROOT / "data" / f"holdout_{name}.csv")
        x = (h.search_term + " " + h.product_title + " " + h.category).map(clean_text).tolist()
        rules = [legacy.rule_based_predict(r.search_term, r.product_title, r.category) for r in h.itertuples()]
        f = lambda p: round(f1_score(h.relevance_label, p, labels=legacy.LABELS, average="macro", zero_division=0), 3)  # noqa: E731
        out[name] = (f(rules), f(pipe.predict(x)))
        # probability columns must follow pipe.classes_; check the reorder used by the legacy code
        proba = pd.DataFrame(pipe.predict_proba(x), columns=list(pipe.classes_))[legacy.LABELS].values
        assert (np.array(legacy.LABELS)[proba.argmax(1)] == pipe.predict(x)).all()
    return out


def test_historical_holdout_results_reproduce_exactly():
    """The four committed holdout numbers (reports/holdout_evaluation.csv) must reproduce with the v1 cleaner."""
    assert _holdout_scores() == {"representative": (0.506, 0.550), "challenge": (0.198, 0.447)}


def test_original_benchmark_files_unchanged():
    """B0 data is frozen: hashes recorded at the Phase 0 audit."""
    import hashlib
    expected = {
        "products.csv": None, "search_terms.csv": None, "search_term_labels.csv": None,
        "holdout_representative.csv": None, "holdout_challenge.csv": None,
    }
    import json
    audit = json.loads((ROOT / "reports" / "phase0" / "audit_results.json").read_text())
    for name in expected:
        assert hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() == audit["input_sha256"][name]


def test_legacy_cv_works_with_arrow_backed_strings():
    """pandas 3 + pyarrow stores strings as Arrow arrays; sklearn's CV indexing must still work."""
    import modeling as legacy
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline

    df = legacy.load_dataset()
    y = df["relevance_label"].to_numpy(dtype=object)
    pipe = Pipeline([("v", CountVectorizer()), ("c", LogisticRegression(max_iter=1000))])
    pred = cross_val_predict(pipe, df["combined_text"].tolist(), y, cv=GroupKFold(3),
                             groups=df["product_id"].to_numpy(dtype=object))
    assert len(pred) == len(y)
