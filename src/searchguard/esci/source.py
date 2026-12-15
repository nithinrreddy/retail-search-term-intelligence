"""Where ESCI comes from, pinned to one commit, with the hashes the files must have.

The SHA-256 values are the Git LFS object ids recorded in the repository's
pointer files at the pinned commit; the LICENSE hash was computed from the file
at the same commit. Verified 2026-12-14.
"""

COMMIT = "7916cdf6ab75a462e77f20ab40428a10923998d5"
REPO = "amazon-science/esci-data"
LFS_BASE = f"https://media.githubusercontent.com/media/{REPO}/{COMMIT}/shopping_queries_dataset"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"

FILES = {
    "shopping_queries_dataset_examples.parquet": {
        "url": f"{LFS_BASE}/shopping_queries_dataset_examples.parquet",
        "sha256": "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
        "bytes": 51286808,
    },
    "shopping_queries_dataset_products.parquet": {
        "url": f"{LFS_BASE}/shopping_queries_dataset_products.parquet",
        "sha256": "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
        "bytes": 1108857465,
    },
    "LICENSE": {
        "url": f"{RAW_BASE}/LICENSE",
        "sha256": "09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b",
        "bytes": None,
    },
}

LICENSE_NAME = "Apache-2.0"

# Published in the repository README (Table 1, reduced/"small" version, English).
# Used only to sanity-check our own counts, never copied into reports.
README_EXPECTED_US_SMALL = {
    "train": {"queries": 20888, "judgements": 419653},
    "test": {"queries": 8956, "judgements": 181701},
}

CITATION = (
    "Reddy, C. K., Màrquez, L., Valero, F., Rao, N., Zaragoza, H., Bandyopadhyay, S., "
    "Biswas, A., Xing, A., & Subbian, K. (2022). Shopping Queries Dataset: A Large-Scale "
    "ESCI Benchmark for Improving Product Search. arXiv:2206.06588."
)
