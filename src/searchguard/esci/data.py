"""Load ESCI splits with product text joined in.

The locked test split is only returned when ``final_eval=True`` is passed
explicitly. Every final evaluation is logged by the caller in the run registry.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from searchguard.paths import resolve

TRAIN_SIDE = {"train_fit", "dev", "calib"}
UNSEEN_PRODUCT = {"unseen_product_train": "train", "unseen_product_eval": "eval"}


class LockedSplitError(PermissionError):
    pass


def subset_dir(cfg: dict) -> Path:
    return resolve(cfg["paths"]["processed_dir"]) / cfg["subset"]["name"]


def load_config(path) -> dict:
    return yaml.safe_load(open(path))


def manifest(cfg: dict) -> dict:
    return json.loads((subset_dir(cfg) / "manifest.json").read_text())


def load_split(cfg: dict, name: str, final_eval: bool = False, columns: str = "") -> pd.DataFrame:
    if name == "test" and not final_eval:
        raise LockedSplitError("The official test split is locked. Pass final_eval=True (CLI: --final-eval) "
                               "only for the single final evaluation of a finished model.")
    d = subset_dir(cfg)
    if name in TRAIN_SIDE or name == "test":
        where = f"p.split = '{name}'"
    elif name in UNSEEN_PRODUCT:
        where = f"p.unseen_product_role = '{UNSEEN_PRODUCT[name]}'"
    else:
        raise ValueError(f"unknown split {name}")
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT p.example_id, p.query_id, p.query, p.query_norm, p.product_id, p.esci_label,
               pr.product_title, pr.product_brand, pr.product_color, pr.product_text
        FROM read_parquet('{(d / 'pairs.parquet').as_posix()}') p
        LEFT JOIN read_parquet('{(d / 'products.parquet').as_posix()}') pr USING (product_id)
        WHERE {where}
        ORDER BY p.query_id, p.example_id
    """).df()
    con.close()
    for c in ["product_title", "product_brand", "product_color", "product_text"]:
        df[c] = df[c].fillna("")
    return df
