"""Lexical relevance scorers and pair features.

- keyword_overlap: share of query words that appear in the product's title, brand or colour.
- BM25: Okapi BM25 of the query against product_text, with document frequencies and
  average length fitted on the training products only (no test statistics leak in).

Both produce a score, not a class. To compare them with classifiers on
classification metrics, ``ScoreToClass`` learns a mapping from score features to
ESCI classes on the training split (protocol §5).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from searchguard.evaluation.metrics import LABELS
from searchguard.text import clean_text_v2

NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _tokens(texts):
    return [set(clean_text_v2(t).split()) for t in texts]


def keyword_overlap(queries, product_short_texts) -> np.ndarray:
    q = _tokens(queries)
    p = _tokens(product_short_texts)
    return np.array([len(a & b) / len(a) if a else 0.0 for a, b in zip(q, p)])


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, product_texts):
        docs = pd.Series(product_texts).drop_duplicates()
        self.vec = CountVectorizer(preprocessor=clean_text_v2, token_pattern=r"(?u)\b\w[\w.]*\b")
        X = self.vec.fit_transform(docs)
        n = X.shape[0]
        df = np.asarray((X > 0).sum(0)).ravel()
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        self.avgdl = float(X.sum(1).mean())
        return self

    def score(self, queries, product_texts) -> np.ndarray:
        D = self.vec.transform(product_texts).tocsr().astype(float)
        dl = np.asarray(D.sum(1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        D = D.tocoo()
        weighted = D.data * (self.k1 + 1) / (D.data + norm[D.row]) * self.idf[D.col]
        Dw = sp.csr_matrix((weighted, (D.row, D.col)), shape=D.shape)
        Q = (self.vec.transform(queries) > 0).astype(float)  # each query term counted once
        return np.asarray(Q.multiply(Dw).sum(1)).ravel()


def within_query_features(query_ids, scores) -> np.ndarray:
    """Score relative to the other candidates of the same query (ESCI gives the candidate list)."""
    s = pd.Series(scores)
    g = s.groupby(np.asarray(query_ids))
    gap_to_best = (s - g.transform("max")).values
    rank_pct = g.rank(pct=True, method="average").values
    return np.column_stack([scores, gap_to_best, rank_pct])


class ScoreToClass:
    """Multinomial logistic regression from (score, gap to best, rank pct) to ESCI class."""

    def fit(self, query_ids, scores, y):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        self.m.fit(within_query_features(query_ids, scores), y)
        return self

    def predict_proba(self, query_ids, scores) -> np.ndarray:
        p = self.m.predict_proba(within_query_features(query_ids, scores))
        cols = list(self.m.classes_)
        return p[:, [cols.index(l) for l in LABELS]]  # explicit E,S,C,I column order


def numeric_features(queries, product_texts) -> np.ndarray:
    """has_number, all query numbers found in product text, some query number missing."""
    out = np.zeros((len(queries), 3))
    for i, (q, p) in enumerate(zip(queries, product_texts)):
        qn = set(NUM_RE.findall(clean_text_v2(q)))
        if not qn:
            continue
        pn = set(NUM_RE.findall(clean_text_v2(p)))
        out[i] = [1.0, float(qn <= pn), float(bool(qn - pn))]
    return out


def brand_in_query(queries, brands) -> np.ndarray:
    out = np.zeros(len(queries))
    for i, (q, b) in enumerate(zip(queries, brands)):
        b = clean_text_v2(b)
        if b and f" {b} " in f" {clean_text_v2(q)} ":
            out[i] = 1.0
    return out
