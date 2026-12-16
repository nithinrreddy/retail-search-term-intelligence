"""Post-hoc calibration of 4-class probabilities.

Models save probabilities, not logits. log(p) differs from the logits only by a
per-row constant, and softmax ignores per-row constants, so log(p) can be used as
logits without loss.

- TemperatureScaling: p' = softmax(log(p) / T). One parameter. Dividing every
  logit of a row by the same positive T keeps their order, so argmax never changes.
- VectorScaling: p' = softmax(w * log(p) + b), per-class w and b (8 parameters),
  fitted by NLL with a small L2 penalty pulling w to 1 and b to 0. Can change argmax.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax

EPS = 1e-12


def to_logits(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probs, EPS, 1.0))


def nll(logits: np.ndarray, y: np.ndarray) -> float:
    return float(-log_softmax(logits, axis=1)[np.arange(len(y)), y].mean())


class Uncalibrated:
    name = "uncalibrated"

    def fit(self, probs, y):
        return self

    def transform(self, probs):
        return probs

    def params(self):
        return {}


class TemperatureScaling:
    name = "temperature"

    def __init__(self, bounds=(0.05, 20.0)):
        self.bounds = bounds

    def fit(self, probs, y):
        z = to_logits(probs)
        lo, hi = np.log(self.bounds[0]), np.log(self.bounds[1])
        r = minimize_scalar(lambda lt: nll(z / np.exp(lt), y), bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-6})
        self.T = float(np.exp(r.x))
        return self

    def transform(self, probs):
        return np.exp(log_softmax(to_logits(probs) / self.T, axis=1))

    def params(self):
        return {"T": round(self.T, 4)}


class VectorScaling:
    name = "vector"

    def __init__(self, l2=1e-3):
        self.l2 = l2

    def fit(self, probs, y):
        z = to_logits(probs)
        k = z.shape[1]

        def loss(theta):
            w, b = theta[:k], theta[k:]
            return nll(z * w + b, y) + self.l2 * (((w - 1) ** 2).sum() + (b ** 2).sum())

        r = minimize(loss, np.r_[np.ones(k), np.zeros(k)], method="L-BFGS-B")
        self.w, self.b = r.x[:k], r.x[k:]
        return self

    def transform(self, probs):
        return np.exp(log_softmax(to_logits(probs) * self.w + self.b, axis=1))

    def params(self):
        return {"w": np.round(self.w, 4).tolist(), "b": np.round(self.b, 4).tolist()}


def make(name: str, cfg: dict):
    if name == "uncalibrated":
        return Uncalibrated()
    if name == "temperature":
        return TemperatureScaling(tuple(cfg["methods"]["temperature"]["bounds"]))
    if name == "vector":
        return VectorScaling(cfg["methods"]["vector_scaling"]["l2"])
    raise ValueError(name)
