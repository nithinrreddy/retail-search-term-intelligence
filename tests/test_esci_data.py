"""Data-quality and split-integrity tests on the processed ESCI subset.

Skipped automatically when the data has not been ingested (e.g. in CI without the
1.1 GB download). Run after: python -m searchguard.esci.ingest
"""

import hashlib
import json

import duckdb
import pytest

from searchguard.esci.data import LockedSplitError, load_split, subset_dir
from searchguard.esci.source import README_EXPECTED_US_SMALL
from searchguard.paths import CONFIGS

CFG_PATH = CONFIGS / "esci_us_small_dev.yaml"

import yaml  # noqa: E402

CFG = yaml.safe_load(open(CFG_PATH))
D = subset_dir(CFG)
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not (D / "manifest.json").exists(), reason="ESCI subset not ingested")]


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    c.execute(f"CREATE VIEW pairs AS SELECT * FROM read_parquet('{(D / 'pairs.parquet').as_posix()}')")
    c.execute(f"CREATE VIEW products AS SELECT * FROM read_parquet('{(D / 'products.parquet').as_posix()}')")
    c.execute(f"""CREATE VIEW raw AS SELECT * FROM read_parquet('{(D.parents[2] / 'external' / 'esci' /
              'shopping_queries_dataset_examples.parquet').as_posix()}')
              WHERE product_locale = 'us' AND small_version = 1""")
    yield c
    c.close()


def one(c, sql):
    return c.execute(sql).fetchall()[0][0]


def test_manifest_hashes_match_outputs():
    m = json.loads((D / "manifest.json").read_text())
    for o in m["outputs"].values():
        assert hashlib.sha256((D / o["file"]).read_bytes()).hexdigest() == o["sha256"]


def test_all_quality_checks_passed():
    m = json.loads((D / "manifest.json").read_text())
    assert [k for k, v in m["quality_checks"].items() if not v["passed"]] == []


def test_counts_match_published_readme(con):
    for s, exp in README_EXPECTED_US_SMALL.items():
        assert one(con, f"SELECT count(*) FROM pairs WHERE official_split = '{s}'") == exp["judgements"]
        assert one(con, f"SELECT count(DISTINCT query_id) FROM pairs WHERE official_split = '{s}'") == exp["queries"]


def test_official_test_split_is_complete_and_untouched(con):
    """Every raw test row is present, labelled 'test', with its original label and product."""
    assert one(con, "SELECT count(*) FROM pairs WHERE split = 'test'") == one(con, "SELECT count(*) FROM raw WHERE split = 'test'")
    assert one(con, """SELECT count(*) FROM raw r LEFT JOIN pairs p USING (example_id)
                       WHERE r.split = 'test' AND (p.split IS DISTINCT FROM 'test'
                       OR p.esci_label IS DISTINCT FROM r.esci_label OR p.product_id IS DISTINCT FROM r.product_id
                       OR p.query_id IS DISTINCT FROM r.query_id)""") == 0


def test_no_official_test_row_in_training_side(con):
    assert one(con, "SELECT count(*) FROM pairs WHERE official_split = 'test' AND split <> 'test'") == 0


def test_no_query_id_in_two_splits(con):
    assert one(con, "SELECT count(*) FROM (SELECT query_id FROM pairs GROUP BY 1 HAVING count(DISTINCT split) > 1)") == 0


def test_no_normalised_query_text_shared_across_splits(con):
    assert one(con, """SELECT count(*) FROM (SELECT query_norm FROM pairs
                       WHERE split IN ('train_fit','dev','calib','test') GROUP BY 1 HAVING count(DISTINCT split) > 1)""") == 0


def test_query_groups_complete(con):
    """A query's rows are never split: each query has as many rows as in the raw data."""
    assert one(con, """SELECT count(*) FROM (SELECT query_id, count(*) n FROM pairs GROUP BY 1) a
                       JOIN (SELECT query_id, count(*) n FROM raw GROUP BY 1) b USING (query_id) WHERE a.n <> b.n""") == 0


def test_duplicates_of_test_removed_only_from_training_side(con):
    assert one(con, """SELECT count(*) FROM pairs e JOIN (SELECT DISTINCT query_norm FROM pairs WHERE split='test') t
                       USING (query_norm) WHERE e.split IN ('train_fit','dev','calib')""") == 0
    assert one(con, "SELECT count(*) FROM pairs WHERE split = 'excluded_duplicate_of_test' AND official_split <> 'train'") == 0


def test_unseen_product_experiment_is_product_disjoint(con):
    assert one(con, """SELECT count(*) FROM (SELECT DISTINCT product_id FROM pairs WHERE unseen_product_role='eval')
                       JOIN (SELECT DISTINCT product_id FROM pairs WHERE unseen_product_role='train') USING (product_id)""") == 0
    assert one(con, "SELECT count(*) FROM pairs WHERE unseen_product_role IS NOT NULL AND official_split = 'test'") == 0


def test_every_pair_has_product_text(con):
    assert one(con, """SELECT count(*) FROM pairs p LEFT JOIN products r USING (product_id)
                       WHERE r.product_id IS NULL OR r.product_text IS NULL OR r.product_text = ''""") == 0


def test_locked_split_needs_explicit_flag():
    with pytest.raises(LockedSplitError):
        load_split(CFG, "test")


def test_split_sizes_match_manifest(con):
    m = json.loads((D / "manifest.json").read_text())
    for s in ["train_fit", "dev", "calib", "test"]:
        assert one(con, f"SELECT count(*) FROM pairs WHERE split='{s}'") == m["split_sizes"][s]["rows"]
