"""ESCI ingestion: raw Parquet -> validated, filtered Parquet + DuckDB catalog + manifest.

Steps
1. Verify raw files against pinned SHA-256 hashes (searchguard.esci.source).
2. Schema checks on the raw files.
3. Filter inside DuckDB to the configured locale and version (both official splits).
4. Keep only products referenced by those examples; build a compact product_text.
5. Data-quality checks; any failed blocking check stops the run.
6. Assign leakage-controlled splits (searchguard.esci.splits).
7. Write pairs.parquet, products.parquet, a DuckDB file with views, and manifest.json.

Idempotent: if manifest.json records the same input fingerprint and every output
still has its recorded hash, nothing is rebuilt. Use --force to rebuild.

Run:  python -m searchguard.esci.ingest [--config configs/esci_us_small_dev.yaml] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import duckdb
import yaml

from searchguard.esci import quality, splits
from searchguard.esci.download import download, sha256
from searchguard.esci.source import CITATION, COMMIT, FILES, LICENSE_NAME, REPO
from searchguard.paths import CONFIGS, ROOT, resolve

CODE_FILES = ["src/searchguard/esci/ingest.py", "src/searchguard/esci/splits.py",
              "src/searchguard/esci/quality.py", "src/searchguard/text.py"]


def fingerprint(cfg: dict) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(cfg, sort_keys=True).encode())
    for name, spec in sorted(FILES.items()):
        h.update(f"{name}:{spec['sha256']}".encode())
    for f in CODE_FILES:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def up_to_date(out_dir: Path, fp: str) -> bool:
    m = out_dir / "manifest.json"
    if not m.exists():
        return False
    man = json.loads(m.read_text())
    if man.get("input_fingerprint") != fp:
        return False
    return all((out_dir / o["file"]).exists() and sha256(out_dir / o["file"]) == o["sha256"]
               for o in man["outputs"].values())


def ingest(config_path: Path, force: bool = False) -> dict:
    cfg = yaml.safe_load(open(config_path))
    raw_dir = resolve(cfg["paths"]["raw_dir"])
    out_dir = resolve(cfg["paths"]["processed_dir"]) / cfg["subset"]["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg)
    if not force and up_to_date(out_dir, fp):
        print(f"Up to date: {out_dir} (fingerprint {fp[:12]}). Use --force to rebuild.")
        return json.loads((out_dir / "manifest.json").read_text())

    t0 = time.time()
    raw_status = download(raw_dir)  # verifies hashes; downloads only if missing
    ex_path = raw_dir / "shopping_queries_dataset_examples.parquet"
    pr_path = raw_dir / "shopping_queries_dataset_products.parquet"

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    checks = quality.schema_checks(con, str(ex_path), str(pr_path))
    if quality.blocking_failures(checks):
        raise RuntimeError(f"schema checks failed: {quality.blocking_failures(checks)}")

    loc, flag = cfg["subset"]["locale"], cfg["subset"]["version_flag"]
    con.execute(f"""
        CREATE TABLE ex AS
        SELECT example_id, query, query_id, product_id, product_locale, esci_label,
               small_version, large_version, split
        FROM read_parquet('{ex_path}')
        WHERE product_locale = '{loc}' AND {flag} = 1
    """)
    n_bullet = int(cfg["product_text"]["max_bullet_chars"])
    con.execute(f"""
        CREATE TABLE pr AS
        SELECT p.product_id, p.product_title, p.product_description, p.product_bullet_point,
               p.product_brand, p.product_color, p.product_locale,
               trim(concat_ws(' | ',
                    nullif(trim(p.product_title), ''),
                    CASE WHEN nullif(trim(p.product_brand), '') IS NOT NULL THEN 'brand: ' || trim(p.product_brand) END,
                    CASE WHEN nullif(trim(p.product_color), '') IS NOT NULL THEN 'color: ' || trim(p.product_color) END,
                    nullif(left(trim(p.product_bullet_point), {n_bullet}), ''))) AS product_text
        FROM read_parquet('{pr_path}') p
        WHERE p.product_locale = '{loc}'
          AND p.product_id IN (SELECT DISTINCT product_id FROM ex)
    """)
    checks.update(quality.table_checks(con))
    failed = quality.blocking_failures(checks)
    if failed:
        raise RuntimeError(f"blocking data-quality checks failed: {failed}")

    # official train/test product overlap (answers protocol §3, open question 2)
    overlap = con.execute("""
        SELECT count(DISTINCT a.product_id) FROM ex a JOIN ex b USING (product_id)
        WHERE a.split = 'test' AND b.split = 'train'""").fetchall()[0][0]
    test_products = con.execute("SELECT count(DISTINCT product_id) FROM ex WHERE split='test'").fetchall()[0][0]
    test_rows_with_seen_product = con.execute("""
        SELECT count(*) FROM ex WHERE split='test'
        AND product_id IN (SELECT product_id FROM ex WHERE split='train')""").fetchall()[0][0]

    ex_df = con.execute("SELECT * FROM ex ORDER BY example_id").df().rename(columns={"split": "official_split"})
    pairs, split_report = splits.assign_splits(ex_df.rename(columns={"official_split": "split"}).assign(official_split=ex_df["official_split"]), cfg)
    pairs = pairs[["example_id", "query_id", "query", "query_norm", "query_tokenset", "product_id",
                   "esci_label", "official_split", "split", "unseen_product_role"]]

    # integrity: the official test split must come through unchanged
    raw_test = con.execute("SELECT count(*), count(DISTINCT query_id) FROM ex WHERE split='test'").fetchall()[0]
    our_test = (int((pairs.split == "test").sum()), int(pairs.loc[pairs.split == "test", "query_id"].nunique()))
    if tuple(raw_test) != our_test:
        raise RuntimeError(f"test split changed: raw {raw_test} vs processed {our_test}")

    con.register("pairs_df", pairs)
    con.execute(f"COPY (SELECT * FROM pairs_df ORDER BY example_id) TO '{out_dir / 'pairs.parquet'}' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM pr ORDER BY product_id) TO '{out_dir / 'products.parquet'}' (FORMAT parquet)")

    db_path = out_dir / "esci.duckdb"
    db_path.unlink(missing_ok=True)
    db = duckdb.connect(str(db_path))
    db.execute(f"CREATE VIEW pairs AS SELECT * FROM read_parquet('{(out_dir / 'pairs.parquet').as_posix()}')")
    db.execute(f"CREATE VIEW products AS SELECT * FROM read_parquet('{(out_dir / 'products.parquet').as_posix()}')")
    db.close()

    def stats(df):
        return {"rows": int(len(df)), "queries": int(df.query_id.nunique()),
                "products": int(df.product_id.nunique()),
                "labels": {k: int(v) for k, v in df.esci_label.value_counts().sort_index().items()}}

    split_sizes = {s: stats(pairs[pairs.split == s]) for s in
                   ["train_fit", "dev", "calib", "test", "excluded_duplicate_of_test", "not_sampled"]}
    split_sizes["unseen_product_train"] = stats(pairs[pairs.unseen_product_role == "train"])
    split_sizes["unseen_product_eval"] = stats(pairs[pairs.unseen_product_role == "eval"])

    manifest = {
        "dataset": "Amazon Shopping Queries Dataset (ESCI)",
        "citation": CITATION,
        "source": {"repo": REPO, "commit": COMMIT, "license": LICENSE_NAME,
                   "files": {k: {"sha256": v["sha256"], "url": v["url"]} for k, v in FILES.items()},
                   "raw_status": raw_status},
        "config_file": str(Path(config_path).resolve().relative_to(ROOT)),
        "config": cfg,
        "input_fingerprint": fp,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 1),
        "environment": {"python": platform.python_version(), "duckdb": duckdb.__version__},
        "filtered_counts": {
            "examples_rows": int(len(pairs)),
            "products_rows": int(con.execute("SELECT count(*) FROM pr").fetchall()[0][0]),
            "official_test_products": int(test_products),
            "official_test_products_also_in_official_train": int(overlap),
            "official_test_rows_whose_product_is_in_official_train": int(test_rows_with_seen_product),
        },
        "split_report": split_report,
        "split_sizes": split_sizes,
        "quality_checks": checks,
        "outputs": {k: {"file": f, "sha256": sha256(out_dir / f)} for k, f in
                    [("pairs", "pairs.parquet"), ("products", "products.parquet")]},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "esci_us_small_dev.yaml"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    m = ingest(Path(a.config), a.force)
    print(json.dumps({k: m[k] for k in ["filtered_counts", "split_report", "split_sizes"]}, indent=1))
    bad = [k for k, v in m["quality_checks"].items() if not v["passed"]]
    print("quality checks:", len(m["quality_checks"]), "run;", "not passed:", bad or "none")


if __name__ == "__main__":
    main()
