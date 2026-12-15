"""Leakage-controlled splits for the ESCI development subset.

Rules (docs/experiment_protocol.md §3-4):

1. The official test split is never modified, sampled or moved. Every test row is kept.
2. A training-side query whose *normalised* text (clean_text_v2) equals the
   normalised text of any official test query is removed from all
   training-derived splits. The removal is counted and reported.
3. Training-derived splits (train_fit, dev, calib) are assigned per normalised
   query text, so identical texts with different query_ids land together and a
   query group is never cut.
4. Near-duplicates (same words in a different order) are measured with an O(n)
   token-set key and reported. They are not removed: the counts are small
   (see the ingestion report), and an all-pairs similarity search over ~30k
   queries would cost far more than it protects.
5. The unseen-product experiment is separate. It guarantees product
   disjointness only; queries may appear on both of its sides.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from searchguard.text import clean_text_v2


def token_set_key(norm: str) -> str:
    return " ".join(sorted(set(norm.split())))


def assign_splits(ex: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """ex: one row per example with query, query_id, product_id, split (official)."""
    s = cfg["splits"]
    seed = cfg["subset"]["seed"]
    ex = ex.copy()
    qtext = ex.drop_duplicates("query_id")[["query_id", "query", "split"]].copy()
    qtext["query_norm"] = qtext["query"].map(clean_text_v2)
    qtext["query_tokenset"] = qtext["query_norm"].map(token_set_key)
    ex = ex.merge(qtext[["query_id", "query_norm", "query_tokenset"]], on="query_id", how="left")

    test_q = qtext[qtext.split == "test"]
    train_q = qtext[qtext.split == "train"]
    test_norm = set(test_q.query_norm)
    conflict = train_q.query_norm.isin(test_norm)

    # near-duplicate diagnostic: same token set, different normalised text
    test_tok = set(test_q.query_tokenset)
    near = (~conflict) & train_q.query_tokenset.isin(test_tok)

    eligible = train_q[~conflict]
    keys = np.array(sorted(eligible.query_norm.unique()))
    rng = np.random.default_rng(seed)
    keys = keys[rng.permutation(len(keys))]
    n_take = int(round(cfg["subset"]["train_query_fraction"] * len(keys)))
    chosen = keys[:n_take]
    n_dev = int(round(s["dev_fraction"] * n_take))
    n_cal = int(round(s["calib_fraction"] * n_take))
    role = {k: "dev" for k in chosen[:n_dev]}
    role.update({k: "calib" for k in chosen[n_dev:n_dev + n_cal]})
    role.update({k: "train_fit" for k in chosen[n_dev + n_cal:]})

    conflict_norm = set(train_q[conflict].query_norm)

    def label(row_split, norm):
        if row_split == "test":
            return "test"
        if norm in conflict_norm:
            return "excluded_duplicate_of_test"
        return role.get(norm, "not_sampled")

    ex["split"] = [label(a, b) for a, b in zip(ex["official_split"], ex["query_norm"])]

    # unseen-product experiment (product-disjoint only), built from the sampled training pool
    pool = ex["split"].isin(["train_fit", "dev", "calib"])
    products = np.array(sorted(ex.loc[pool, "product_id"].unique()))
    prng = np.random.default_rng(seed + 1)
    n_hold = int(round(s["unseen_product"]["heldout_product_fraction"] * len(products)))
    held = set(products[prng.permutation(len(products))[:n_hold]])
    ex["unseen_product_role"] = None
    ex.loc[pool & ex.product_id.isin(held), "unseen_product_role"] = "eval"
    ex.loc[pool & ~ex.product_id.isin(held), "unseen_product_role"] = "train"

    up_eval_q = set(ex.loc[ex.unseen_product_role == "eval", "query_id"])
    up_train_q = set(ex.loc[ex.unseen_product_role == "train", "query_id"])
    report = {
        "official_train_queries": int(len(train_q)),
        "official_test_queries": int(len(test_q)),
        "train_queries_removed_exact_normalised_duplicate_of_test": int(conflict.sum()),
        "train_rows_removed_exact_normalised_duplicate_of_test": int((ex.split == "excluded_duplicate_of_test").sum()),
        "train_queries_tokenset_near_duplicate_of_test_kept": int(near.sum()),
        "eligible_normalised_train_query_texts": int(len(keys)),
        "sampled_normalised_query_texts": int(n_take),
        "unseen_product": {
            "heldout_products": int(n_hold),
            "eval_rows": int((ex.unseen_product_role == "eval").sum()),
            "train_rows": int((ex.unseen_product_role == "train").sum()),
            "eval_queries": int(len(up_eval_q)),
            "eval_queries_also_in_train_side": int(len(up_eval_q & up_train_q)),
        },
    }
    return ex, report
