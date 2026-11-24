"""Evaluate the rules baseline and the saved ML model on the frozen holdout sets.

These two files were labeled by hand, after the model was already trained,
and are never used for training or threshold tuning. See docs/holdout_labeling_guide.md
for how the labels were made.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

from text_cleaning import clean_text
from modeling import rule_based_predict, LABELS, df_to_markdown_table

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def load_holdout(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename)
    df["combined_text"] = (
        df["search_term"] + " " + df["product_title"] + " " + df["category"]
    ).apply(clean_text)
    return df


def evaluate(y_true, y_pred, y_proba, model_name):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)

    roc_auc = np.nan
    if y_proba is not None:
        y_true_bin = label_binarize(y_true, classes=LABELS)
        try:
            roc_auc = roc_auc_score(y_true_bin, y_proba, average="macro", multi_class="ovr")
        except ValueError:
            pass

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    return {
        "model": model_name,
        "precision_macro": round(precision, 3),
        "recall_macro": round(recall, 3),
        "f1_macro": round(f1, 3),
        "mcc": round(mcc, 3),
        "roc_auc_macro": round(roc_auc, 3) if not np.isnan(roc_auc) else "n/a",
        "confusion_matrix": cm,
    }


def print_result(result):
    print(f"\n{result['model']}")
    print(f"  precision (macro): {result['precision_macro']}")
    print(f"  recall    (macro): {result['recall_macro']}")
    print(f"  f1        (macro): {result['f1_macro']}")
    print(f"  MCC:               {result['mcc']}")
    print(f"  ROC-AUC   (macro): {result['roc_auc_macro']}")
    print(f"  confusion matrix (rows=true, cols=pred, order={LABELS}):")
    print(f"  {result['confusion_matrix']}")


def evaluate_set(df, pipeline, set_name):
    y_true = df["relevance_label"].values
    texts = df["combined_text"].tolist()

    rule_preds = [
        rule_based_predict(row.search_term, row.product_title, row.category)
        for row in df.itertuples()
    ]
    ml_preds = pipeline.predict(texts)
    ml_proba = pipeline.predict_proba(texts)
    class_order = list(pipeline.classes_)
    ml_proba = pd.DataFrame(ml_proba, columns=class_order)[LABELS].values

    results = [
        evaluate(y_true, rule_preds, None, f"[{set_name}] Rules baseline"),
        evaluate(y_true, ml_preds, ml_proba, f"[{set_name}] ML model (BoW + Logistic Regression)"),
    ]
    for r in results:
        print_result(r)
    return results


def breakdown_by_challenge_type(df, pipeline):
    """Only for the challenge set -- merge in challenge_type AFTER predictions, for reporting only."""
    meta = pd.read_csv(DATA_DIR / "holdout_challenge_metadata.csv")
    merged = df.merge(meta, on="term_id", how="left")

    texts = merged["combined_text"].tolist()
    merged["ml_pred"] = pipeline.predict(texts)
    merged["rule_pred"] = [
        rule_based_predict(row.search_term, row.product_title, row.category)
        for row in merged.itertuples()
    ]
    merged["ml_correct"] = merged["ml_pred"] == merged["relevance_label"]
    merged["rule_correct"] = merged["rule_pred"] == merged["relevance_label"]

    summary = merged.groupby("challenge_type")[["ml_correct", "rule_correct"]].mean().round(2)
    summary["n"] = merged.groupby("challenge_type").size()
    return summary.reset_index()


def main():
    pipeline = joblib.load(MODELS_DIR / "best_model.joblib")

    rep_df = load_holdout("holdout_representative.csv")
    chal_df = load_holdout("holdout_challenge.csv")

    print("=" * 10, "REPRESENTATIVE SET", "=" * 10)
    rep_results = evaluate_set(rep_df, pipeline, "representative")

    print("\n" + "=" * 10, "CHALLENGE SET", "=" * 10)
    chal_results = evaluate_set(chal_df, pipeline, "challenge")

    print("\n" + "=" * 10, "CHALLENGE SET BY DIFFICULTY TYPE", "=" * 10)
    breakdown = breakdown_by_challenge_type(chal_df, pipeline)
    print(breakdown.to_string(index=False))

    all_results = rep_results + chal_results
    comparison_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "confusion_matrix"} for r in all_results]
    )

    REPORTS_DIR.mkdir(exist_ok=True)
    comparison_df.to_csv(REPORTS_DIR / "holdout_evaluation.csv", index=False)

    with open(REPORTS_DIR / "holdout_evaluation.md", "w") as f:
        f.write("# Holdout Evaluation\n\n")
        f.write(
            "Both sets were labeled by hand, after the model was already trained, "
            "and were never used for training or threshold tuning. See "
            "docs/holdout_labeling_guide.md for the labeling rules.\n\n"
        )
        f.write("## Representative set (54 rows) -- ordinary search terms\n\n")
        f.write(df_to_markdown_table(comparison_df[comparison_df["model"].str.contains("representative")]))
        f.write("\n\n## Challenge set (36 rows) -- deliberately hard cases\n\n")
        f.write(
            "This set is NOT a fair estimate of real-world performance -- every row "
            "was picked specifically to be a case where simple word matching fails. "
            "It exists to test whether the ML model generalizes beyond word overlap, "
            "not to represent typical traffic.\n\n"
        )
        f.write(df_to_markdown_table(comparison_df[comparison_df["model"].str.contains("challenge")]))
        f.write("\n\n## Challenge set by difficulty type\n\n")
        f.write(df_to_markdown_table(breakdown))
        f.write(
            "\n\n`ml_correct` / `rule_correct` are the fraction of rows in that "
            "difficulty type each approach got right.\n"
        )

    print(f"\nSaved {REPORTS_DIR / 'holdout_evaluation.md'}")


if __name__ == "__main__":
    main()
