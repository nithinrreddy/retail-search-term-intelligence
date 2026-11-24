"""Generate unlabeled holdout files for manual review: representative + challenge sets."""

from pathlib import Path
from difflib import SequenceMatcher

import pandas as pd

from text_cleaning import clean_text

DATA_DIR = Path("data")
DUPLICATE_THRESHOLD = 0.88  # a bit looser than the training-time check, so we catch more


# realistic queries, no deliberate tricks -- what an actual report would contain
REPRESENTATIVE_TERMS = {
    "P001": [
        "running shoes under 100 dollars", "lightweight jogging shoes", "running shoe sale",
        "shoes for flat feet running", "running sneakers for men", "cross training shoes",
        "walking shoes for women", "road running shoes for men", "best cushioned running shoes",
    ],
    "P002": [
        "mens hiking boots waterproof", "boots for day hikes", "insulated winter hiking boots",
        "work boots steel toe", "hiking boots size 11", "trail running shoes",
        "waterproof ankle boots", "snow boots for women", "lightweight hiking boots for backpacking",
    ],
    "P003": [
        "pillow for back sleepers", "best pillow for neck support", "restwell bedding products",
        "cooling gel pillow", "body pillow for side sleeping", "throw pillows for couch",
        "pillow cases queen size", "firm memory foam pillow", "pillow for hot sleepers",
    ],
    "P004": [
        "best blender for protein shakes", "blender with ice crusher", "kitchencore appliance reviews",
        "food processor for chopping vegetables", "blender jar replacement part", "immersion hand blender",
        "smoothie maker machine", "blender for daily smoothies", "quiet blender for apartments",
    ],
    "P005": [
        "vitamin c serum before bed", "best face serum for glow", "lumera skincare products",
        "anti aging serum for wrinkles", "serum for oily acne prone skin", "vitamin c tablets for immunity",
        "lightweight daily face cream", "30ml serum bottle dropper", "serum for dark spots and sun damage",
    ],
    "P006": [
        "gaming chair reviews and ratings", "gaming chair for lower back pain", "apexor chair size and weight limit",
        "breathable mesh seat for desk work", "gaming desk and chair setup", "pc gaming accessories",
        "chair with good back support for long sitting", "gaming chair with footrest", "racing style gaming chair",
    ],
}

# (search_term, challenge_type) -- challenge_type is NOT written into the labeling file
CHALLENGE_TERMS = {
    "P001": [
        ("sneakers for jogging", "synonym_no_overlap"),
        ("shoe rack organizer", "misleading_overlap"),
        ("running shoe repair instructions", "informational"),
        ("best running shoes for jogging", "commercial_investigation"),
        ("adidas running shoes", "competitor_brand"),
        ("asics gel kayano", "competitor_brand"),
    ],
    "P002": [
        ("footwear for mountain trails", "synonym_no_overlap"),
        ("boot cut jeans", "misleading_overlap"),
        ("how to re-waterproof leather boots", "informational"),
        ("best hiking boots for wide feet", "commercial_investigation"),
        ("columbia hiking boots", "competitor_brand"),
        ("salomon hiking boots", "competitor_brand"),
    ],
    "P003": [
        ("head support cushion for sleeping", "synonym_no_overlap"),
        ("pillow fight toys for kids", "misleading_overlap"),
        ("how to wash a memory foam pillow", "informational"),
        ("best pillow for neck pain reviews", "commercial_investigation"),
        ("purple pillow", "competitor_brand"),
        ("casper pillow", "competitor_brand"),
    ],
    "P004": [
        ("machine for crushing ice and making smoothies", "synonym_no_overlap"),
        ("blender attachment for stand mixer", "misleading_overlap"),
        ("how to clean a blender after use", "informational"),
        ("best blender for smoothies reviews", "commercial_investigation"),
        ("breville blender", "competitor_brand"),
        ("cuisinart blender", "competitor_brand"),
    ],
    "P005": [
        ("brightening face treatment drops", "synonym_no_overlap"),
        ("serum designed specifically for hair growth and shine", "misleading_overlap"),
        ("how to apply vitamin c serum correctly", "informational"),
        ("does vitamin c serum really work", "commercial_investigation"),
        ("paulas choice vitamin c serum", "competitor_brand"),
        ("drunk elephant vitamin c serum", "competitor_brand"),
    ],
    "P006": [
        ("comfortable seat for long gaming sessions", "synonym_no_overlap"),
        ("chair cover protector", "misleading_overlap"),
        ("steps to put together a mesh office chair", "informational"),
        ("best gaming chair for back pain reviews", "commercial_investigation"),
        ("razer gaming chair", "competitor_brand"),
        ("dxracer gaming chair", "competitor_brand"),
    ],
}


def load_training_terms_by_product():
    labels = pd.read_csv(DATA_DIR / "search_term_labels.csv")
    labels["clean"] = labels["search_term"].apply(clean_text)
    return labels.groupby("product_id")["clean"].apply(list).to_dict()


def check_against_training(new_terms_by_product: dict, training_by_product: dict, set_name: str):
    """Print any new term that's too close to an existing training term for the same product."""
    problems = []
    for pid, terms in new_terms_by_product.items():
        training_terms = training_by_product.get(pid, [])
        for term in terms:
            clean_new = clean_text(term)
            for train_term in training_terms:
                ratio = SequenceMatcher(None, clean_new, train_term).ratio()
                if ratio >= DUPLICATE_THRESHOLD:
                    problems.append((pid, term, train_term, round(ratio, 2)))

    if problems:
        print(f"\n[{set_name}] Found {len(problems)} term(s) too close to training data:")
        for pid, new_term, train_term, ratio in problems:
            print(f"  {pid}: {new_term!r} vs training {train_term!r} (similarity {ratio})")
    else:
        print(f"\n[{set_name}] No overlap with training data found.")
    return problems


def build_representative_df():
    products = pd.read_csv(DATA_DIR / "products.csv").set_index("product_id")
    rows = []
    counter = 1
    for pid, terms in REPRESENTATIVE_TERMS.items():
        for term in terms:
            rows.append({
                "term_id": f"R{counter:03d}",
                "product_id": pid,
                "product_title": products.loc[pid, "product_title"],
                "category": products.loc[pid, "category"],
                "search_term": term,
                "relevance_label": "",
                "annotation_notes": "",
            })
            counter += 1
    return pd.DataFrame(rows)


def build_challenge_df():
    products = pd.read_csv(DATA_DIR / "products.csv").set_index("product_id")
    label_rows = []
    meta_rows = []
    counter = 1
    for pid, entries in CHALLENGE_TERMS.items():
        for term, challenge_type in entries:
            term_id = f"C{counter:03d}"
            label_rows.append({
                "term_id": term_id,
                "product_id": pid,
                "product_title": products.loc[pid, "product_title"],
                "category": products.loc[pid, "category"],
                "search_term": term,
                "relevance_label": "",
                "annotation_notes": "",
            })
            meta_rows.append({"term_id": term_id, "challenge_type": challenge_type})
            counter += 1
    return pd.DataFrame(label_rows), pd.DataFrame(meta_rows)


def main():
    training_by_product = load_training_terms_by_product()

    rep_df = build_representative_df()
    chal_df, chal_meta_df = build_challenge_df()

    rep_terms_by_product = rep_df.groupby("product_id")["search_term"].apply(list).to_dict()
    chal_terms_by_product = chal_df.groupby("product_id")["search_term"].apply(list).to_dict()

    rep_problems = check_against_training(rep_terms_by_product, training_by_product, "representative")
    chal_problems = check_against_training(chal_terms_by_product, training_by_product, "challenge")

    if rep_problems or chal_problems:
        print("\nFix the flagged terms above before using these files.")
        return

    rep_df.to_csv(DATA_DIR / "holdout_representative.csv", index=False)
    chal_df.to_csv(DATA_DIR / "holdout_challenge.csv", index=False)
    chal_meta_df.to_csv(DATA_DIR / "holdout_challenge_metadata.csv", index=False)

    print(f"\nWrote {len(rep_df)} rows to holdout_representative.csv")
    print(f"Wrote {len(chal_df)} rows to holdout_challenge.csv")
    print(f"Wrote {len(chal_meta_df)} rows to holdout_challenge_metadata.csv (challenge_type, not for labeling)")


if __name__ == "__main__":
    main()
