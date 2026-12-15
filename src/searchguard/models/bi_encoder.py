"""Sentence-embedding (bi-encoder) relevance classifier.

The pretrained sentence-transformer encodes the query and the product text
*separately*. The encoder is frozen; only a multinomial logistic regression on
the pair features [q, p, |q - p|, q * p] is trained (the feature recipe of
Sentence-BERT, Reimers & Gurevych 2019). A product's vector can be computed
once and reused for every query, which is what makes bi-encoders fast.

Embeddings are cached per text on disk, so the final evaluation reuses the
same encoder without retraining anything.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from searchguard.evaluation.metrics import LABELS


class EmbeddingCache:
    """Encode unique texts once; store vectors in a .npy keyed by a text hash."""

    def __init__(self, model_name: str, max_seq_length: int, batch_size: int, device: str, cache_dir: Path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name

    def _path(self, texts) -> Path:
        h = hashlib.sha256(("\n".join(texts) + self.model_name).encode()).hexdigest()[:16]
        return self.cache_dir / f"emb_{h}.npy"

    def encode(self, texts) -> np.ndarray:
        uniq, inverse = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        uniq = [str(t) for t in uniq]
        path = self._path(uniq)
        if path.exists():
            vecs = np.load(path)
        else:
            vecs = self.model.encode(uniq, batch_size=self.batch_size, convert_to_numpy=True,
                                     normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
            np.save(path, vecs)
        return vecs[inverse]


def pair_features(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.hstack([q, p, np.abs(q - p), q * p])


class BiEncoderClassifier:
    def __init__(self, C: float = 1.0, seed: int = 42):
        self.C, self.seed = C, seed

    def fit(self, q: np.ndarray, p: np.ndarray, y) -> "BiEncoderClassifier":
        X = pair_features(q, p)
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced", random_state=self.seed)
        self.clf.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        prob = self.clf.predict_proba(self.scaler.transform(pair_features(q, p)))
        cols = list(self.clf.classes_)
        return prob[:, [cols.index(l) for l in LABELS]]  # explicit E,S,C,I order


def cosine(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Vectors are L2-normalised at encoding time, so the dot product is the cosine."""
    return (q * p).sum(1)
