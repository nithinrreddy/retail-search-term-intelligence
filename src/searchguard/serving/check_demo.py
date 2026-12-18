"""Check the demo before presenting it: runs every scenario on the demo page through the served model.

    python -m searchguard.serving.check_demo

Prints which model is loaded, each scenario's answer versus the expected one, and each product's label.
Exit code 1 if any scenario gives an unexpected answer, so you know before you are in front of people.
"""

from __future__ import annotations

import json
import sys

from fastapi.testclient import TestClient

from searchguard.serving.app import DEMO_PAGE, app
from searchguard.serving.model import BACKENDS, available_backends


def main() -> int:
    c = TestClient(app)
    avail = available_backends()
    print("Models available here:", ", ".join(avail) or "none")
    for b in BACKENDS:
        if b not in avail:
            print(f"  ({b} not available: the switch on the page will show it greyed out)")
    if not avail:
        return 1
    bad = 0
    for name in avail:
        bad += check(c, name)
    print("\nAll scenarios behave as expected." if not bad else f"\n{bad} scenario(s) differ: send this output to fix them.")
    return 1 if bad else 0


def check(c, model_key: str) -> int:
    print(f"\n=== {model_key} ===")
    searches = json.loads((DEMO_PAGE.parent / "scenarios.json").read_text())["searches"]
    bad = 0
    for q, sr in searches.items():
        print(f'\n  search: "{q}"')
        for sit, v in sr["situations"].items():
            waste = sit == "Wasting money"
            ad = sr["wrong"] if waste else sr["ad"]
            rest = ([sr["ad"]["title"]] if waste else [sr["wrong"]["title"]]) + sr["others"]
            body = {"model": model_key, "query": q, "product": {"title": ad["title"]},
                    "other_products": [{"title": t} for t in rest], "clicks": v["clicks"], "orders": v["orders"],
                    "cpc": sr["cpc"], "price": ad["price"], "margin": sr["margin"] / 100, "account_cvr": sr["cvr"] / 100}
            d = c.post("/decide", json=body).json()
            ok = d["action"] == v["expected"]
            bad += not ok
            print(f"  {'OK' if ok else 'XX'}  {sit:26} {d['action']:30} ad looks relevant: {d['relevance']['p_exact_or_substitute']:.2f}"
                  f"   loses money: {d['economics']['p_unprofitable']:.3f}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
