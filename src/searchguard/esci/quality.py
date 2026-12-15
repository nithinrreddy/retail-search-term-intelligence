"""Data-quality checks on the filtered ESCI tables, run inside DuckDB.

Each check returns {"passed": bool, "value": ..., "blocking": bool, "detail": str}.
A failed blocking check stops ingestion; non-blocking results are reported.
"""

from __future__ import annotations

from searchguard.esci.source import README_EXPECTED_US_SMALL

EXPECTED_EXAMPLE_COLUMNS = {
    "example_id": "BIGINT", "query": "VARCHAR", "query_id": "BIGINT", "product_id": "VARCHAR",
    "product_locale": "VARCHAR", "esci_label": "VARCHAR", "small_version": "BIGINT",
    "large_version": "BIGINT", "split": "VARCHAR",
}
EXPECTED_PRODUCT_COLUMNS = {
    "product_id": "VARCHAR", "product_title": "VARCHAR", "product_description": "VARCHAR",
    "product_bullet_point": "VARCHAR", "product_brand": "VARCHAR", "product_color": "VARCHAR",
    "product_locale": "VARCHAR",
}


def _check(passed, value, blocking, detail):
    return {"passed": bool(passed), "value": value, "blocking": blocking, "detail": detail}


def schema_checks(con, raw_examples: str, raw_products: str) -> dict:
    out = {}
    for name, path, expected in [("examples", raw_examples, EXPECTED_EXAMPLE_COLUMNS),
                                 ("products", raw_products, EXPECTED_PRODUCT_COLUMNS)]:
        actual = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()}
        missing = {c: t for c, t in expected.items() if actual.get(c) != t}
        out[f"schema_{name}"] = _check(not missing, sorted(actual), True,
                                       "all expected columns with expected types" if not missing
                                       else f"missing or wrong type: {missing}")
    return out


def table_checks(con) -> dict:
    """Run on tables ex (filtered examples) and pr (filtered products)."""
    q = lambda sql: con.execute(sql).fetchall()[0][0]  # noqa: E731
    c = {}
    for col in ["example_id", "query", "query_id", "product_id", "esci_label", "split"]:
        n = q(f"SELECT count(*) FROM ex WHERE {col} IS NULL")
        c[f"no_nulls_examples_{col}"] = _check(n == 0, n, True, f"{n} null {col}")
    n = q("SELECT count(*) FROM ex WHERE trim(query) = ''")
    c["no_empty_queries"] = _check(n == 0, n, True, f"{n} empty query strings")
    bad = [r[0] for r in con.execute("SELECT DISTINCT esci_label FROM ex WHERE esci_label NOT IN ('E','S','C','I')").fetchall()]
    c["label_domain"] = _check(not bad, bad, True, "labels within {E,S,C,I}")
    bad = [r[0] for r in con.execute("SELECT DISTINCT split FROM ex WHERE split NOT IN ('train','test')").fetchall()]
    c["split_domain"] = _check(not bad, bad, True, "splits within {train,test}")
    n = q("SELECT count(*) - count(DISTINCT example_id) FROM ex")
    c["example_id_unique"] = _check(n == 0, n, True, f"{n} duplicate example_id")
    n = q("SELECT count(*) FROM (SELECT query_id, product_id FROM ex GROUP BY ALL HAVING count(*) > 1)")
    c["query_product_pair_unique"] = _check(n == 0, n, True, f"{n} duplicated (query_id, product_id) pairs")
    n = q("SELECT count(*) FROM (SELECT query_id FROM ex GROUP BY 1 HAVING count(DISTINCT query) > 1)")
    c["one_text_per_query_id"] = _check(n == 0, n, True, f"{n} query_ids with more than one text")
    n = q("SELECT count(*) FROM (SELECT query_id FROM ex GROUP BY 1 HAVING count(DISTINCT split) > 1)")
    c["query_in_one_official_split"] = _check(n == 0, n, True, f"{n} query_ids in both official splits")
    n = q("SELECT count(*) - count(DISTINCT product_id) FROM pr")
    c["product_id_unique"] = _check(n == 0, n, True, f"{n} duplicate product rows after filtering")
    n = q("SELECT count(*) FROM ex LEFT JOIN pr USING (product_id) WHERE pr.product_id IS NULL")
    c["examples_have_product_rows"] = _check(n == 0, n, False, f"{n} example rows whose product is missing from products")
    for col in ["product_title", "product_brand", "product_bullet_point", "product_description"]:
        n = q(f"SELECT count(*) FROM pr WHERE {col} IS NULL OR trim({col}) = ''")
        total = q("SELECT count(*) FROM pr")
        c[f"products_missing_{col}"] = _check(True, n, False, f"{n} of {total} products ({n / total:.1%}) have no {col}")
    # sanity check against the published README counts (warning only)
    got = {s: {"queries": q(f"SELECT count(DISTINCT query_id) FROM ex WHERE split='{s}'"),
               "judgements": q(f"SELECT count(*) FROM ex WHERE split='{s}'")} for s in ["train", "test"]}
    c["counts_match_readme_table1"] = _check(got == README_EXPECTED_US_SMALL, got, False,
                                             f"expected {README_EXPECTED_US_SMALL}")
    return c


def blocking_failures(checks: dict) -> list:
    return [k for k, v in checks.items() if v["blocking"] and not v["passed"]]
