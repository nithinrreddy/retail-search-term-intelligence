# Holdout Evaluation

Both sets were labeled by hand, after the model was already trained, and were never used for training or threshold tuning. See docs/holdout_labeling_guide.md for the labeling rules.

## Representative set (54 rows) -- ordinary search terms

| model | precision_macro | recall_macro | f1_macro | mcc | roc_auc_macro |
|---|---|---|---|---|---|
| [representative] Rules baseline | 0.568 | 0.502 | 0.506 | 0.254 | n/a |
| [representative] ML model (BoW + Logistic Regression) | 0.569 | 0.554 | 0.55 | 0.337 | 0.702 |

## Challenge set (36 rows) -- deliberately hard cases

This set is NOT a fair estimate of real-world performance -- every row was picked specifically to be a case where simple word matching fails. It exists to test whether the ML model generalizes beyond word overlap, not to represent typical traffic.

| model | precision_macro | recall_macro | f1_macro | mcc | roc_auc_macro |
|---|---|---|---|---|---|
| [challenge] Rules baseline | 0.179 | 0.222 | 0.198 | -0.172 | n/a |
| [challenge] ML model (BoW + Logistic Regression) | 0.468 | 0.472 | 0.447 | 0.22 | 0.747 |

## Challenge set by difficulty type

| challenge_type | ml_correct | rule_correct | n |
|---|---|---|---|
| commercial_investigation | 1.0 | 0.67 | 6 |
| competitor_brand | 0.17 | 0.33 | 12 |
| informational | 0.83 | 0.0 | 6 |
| misleading_overlap | 0.5 | 0.0 | 6 |
| synonym_no_overlap | 0.17 | 0.0 | 6 |

`ml_correct` / `rule_correct` are the fraction of rows in that difficulty type each approach got right.
