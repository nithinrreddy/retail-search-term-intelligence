"""Randomised grouped k-fold.

scikit-learn's ``GroupKFold`` (before 1.6) is deterministic: repeating it gives the
same folds every time, so "repeated CV" would just repeat one split. This
splitter shuffles the groups with a seeded generator, then places each group
in the fold that currently has the fewest rows. Different seeds give different
assignments; no group is ever split across folds; fold sizes stay balanced.
It behaves the same on every scikit-learn version.
"""

from __future__ import annotations

import numpy as np


def randomized_group_kfold(groups, n_splits: int, seed: int):
    """Yield (train_idx, test_idx) pairs. ``groups`` is one label per row."""
    groups = np.asarray(groups)
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(unique) < n_splits:
        raise ValueError(f"{len(unique)} groups cannot fill {n_splits} folds")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    fold_of_group = np.empty(len(unique), dtype=int)
    fold_rows = np.zeros(n_splits, dtype=int)
    for g in order:
        # ties between equally-filled folds are broken randomly too
        candidates = np.flatnonzero(fold_rows == fold_rows.min())
        f = int(rng.choice(candidates))
        fold_of_group[g] = f
        fold_rows[f] += counts[g]
    fold_of_row = fold_of_group[inverse]
    for f in range(n_splits):
        test = np.flatnonzero(fold_of_row == f)
        train = np.flatnonzero(fold_of_row != f)
        yield train, test


def fold_assignment(groups, n_splits: int, seed: int) -> np.ndarray:
    """Return the fold number of every row (useful for tests and logging)."""
    out = np.empty(len(groups), dtype=int)
    for f, (_, test) in enumerate(randomized_group_kfold(groups, n_splits, seed)):
        out[test] = f
    return out
