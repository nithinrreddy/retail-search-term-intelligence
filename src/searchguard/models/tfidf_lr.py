"""TF-IDF + logistic regression query-product classifier (4 ESCI classes).

Feature blocks (all fitted on the training split only):
1. Query word n-grams (1-2), TF-IDF.                       what the shopper asks for
2. Query x product shared-term block: element-wise product of query and product
   unigram TF-IDF vectors in one vocabulary.               which words match
3. Character 3-5-gram cosine (query vs title) and word cosine (query vs product text).
4. Lexical scores: keyword overlap, BM25, BM25 gap to the best candidate, BM25 rank.
5. Numbers (query has a number / all found / some missing) and brand-in-query.

Block 2 is the important one: a model that only sees query words and product
words separately cannot learn whether they *match*, which is why the synthetic
benchmark's model failed on unseen products (audit F5).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from searchguard.evaluation.metrics import LABELS
from searchguard.models import lexical
from searchguard.text import clean_text_v2

TOKEN = r"(?u)\b\w[\w.]*\b"


def short_product(df):
    return (df["product_title"] + " " + df["product_brand"] + " " + df["product_color"]).tolist()


class TfidfLR:
    def __init__(self, C: float = 1.0, seed: int = 42):
        self.C, self.seed = C, seed

    def _dense(self, df, fit: bool):
        q, pt, title = df["query"].tolist(), df["product_text"].tolist(), df["product_title"].tolist()
        qc = self.char.transform(q)
        tc = self.char.transform(title)
        char_cos = np.asarray(normalize(qc).multiply(normalize(tc)).sum(1)).ravel()
        qw, pw = self.shared.transform(q), self.shared.transform(pt)
        word_cos = np.asarray(normalize(qw).multiply(normalize(pw)).sum(1)).ravel()
        bm = self.bm25.score(q, pt)
        dense = np.column_stack([
            char_cos, word_cos,
            lexical.keyword_overlap(q, short_product(df)),
            lexical.within_query_features(df["query_id"].values, bm),
            lexical.numeric_features(q, pt),
            lexical.brand_in_query(q, df["product_brand"].tolist()),
            np.log1p([len(x.split()) for x in q]),
        ])
        if fit:
            self.scaler = StandardScaler().fit(dense)
        return sp.csr_matrix(self.scaler.transform(dense)), qw, pw

    def _features(self, df, fit: bool):
        dense, qw, pw = self._dense(df, fit)
        shared = qw.multiply(pw)  # non-zero only where a term is in both query and product
        return sp.hstack([self.query_vec.transform(df["query"]), shared, dense]).tocsr()

    def fit(self, df):
        q = df["query"].tolist()
        self.query_vec = TfidfVectorizer(preprocessor=clean_text_v2, token_pattern=TOKEN,
                                         ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(q)
        self.shared = TfidfVectorizer(preprocessor=clean_text_v2, token_pattern=TOKEN, min_df=2,
                                      sublinear_tf=True).fit(q + df["product_text"].drop_duplicates().tolist())
        self.char = TfidfVectorizer(preprocessor=clean_text_v2, analyzer="char_wb", ngram_range=(3, 5),
                                    min_df=3, sublinear_tf=True, max_features=200_000).fit(q + df["product_title"].tolist())
        self.bm25 = lexical.BM25().fit(df["product_text"].tolist())
        X = self._features(df, fit=True)
        self.clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced", random_state=self.seed)
        self.clf.fit(X, df["esci_label"].values)
        return self

    def predict_proba(self, df) -> np.ndarray:
        p = self.clf.predict_proba(self._features(df, fit=False))
        cols = list(self.clf.classes_)
        return p[:, [cols.index(l) for l in LABELS]]  # explicit E,S,C,I column order
