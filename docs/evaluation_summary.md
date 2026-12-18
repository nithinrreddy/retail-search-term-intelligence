# Evaluation summary

One page answering the research question with the measured results. Every number links to a generated report. Real-data results (ESCI, human labels) and simulated results (advertising simulator) are kept apart, as the protocol requires.

**Research question.** Can calibrated semantic relevance models combined with statistical estimates of advertising performance improve simulated advertising decision utility while protecting valuable traffic, compared with keyword-based and conventional ML decision policies?

**Short answer.** Partly. On real ESCI judgements the fine-tuned DistilBERT cross-encoder is clearly the best relevance model, and temperature scaling fixes its badly calibrated probabilities. In the simulator, policies that combine calibrated relevance with Bayesian conversion-rate estimates beat keyword and fixed-threshold policies in every scenario, and wrongly exclude far fewer valuable terms. However, an ablation shows the gain comes from the Bayesian treatment of performance data; the relevance model adds nothing measurable to utility. Its measurable role is protection: routing likely Exact or Substitute terms to human review instead of auto-excluding them.

## Hypotheses

| Hypothesis | Result | Evidence |
|---|---|---|
| H1. Neural pairwise models beat lexical baselines on ESCI | **Supported for the cross-encoder, not for frozen sentence embeddings.** DistilBERT minus TF-IDF + LR: macro F1 +0.095 [+0.088, +0.101], nDCG +0.012 [+0.009, +0.015]. Sentence embeddings + LR minus TF-IDF + LR: macro F1 −0.012 [−0.019, −0.007]. | `reports/esci/comparison_test_locked.md` |
| H2. The gain holds for unseen products | **Supported, with a caveat.** On locked-test pairs whose product never appeared in training (165,063 pairs), DistilBERT scores 0.460 [0.454, 0.467] and TF-IDF + LR 0.366 [0.360, 0.372]; the intervals do not overlap (a paired interval was not computed for this slice). The planned product-disjoint experiment was demoted because a query-only model also scored well on it (`reports/esci/generalisation_dev.md`). | `reports/esci/comparison_test_locked.json` (`by_product_novelty`) |
| H3. Calibration lowers calibration error; temperature scaling keeps every prediction | **Supported for temperature scaling.** DistilBERT ECE 0.175 → 0.026 (paired −0.149 [−0.150, −0.149]), Brier 0.653 → 0.604, identical predictions (verified). Vector scaling failed the non-inferiority rule on macro F1 for every model and was not adopted. | `reports/esci/calibration/test_locked.md` |
| H4. Calibrated cost-sensitive policy with review beats keyword and fixed-threshold policies without more wrongful exclusions (simulated) | **Supported in all 3 scenarios.** Risk-aware + review minus fixed-threshold ML: +9,844 to +12,182 simulated dollars per world on average, with the whole 95% band above zero in every scenario; wrongful exclusions of valuable terms about 5–8 per world on average, versus 463–543. **But** the relevance-informed prior adds nothing over a pooled prior (−120 to −53, intervals spanning zero), and in profit the combined policy is no better than the Bayesian financial-only policy; its gain is protection (profitable sales lost per world: 8 vs 34 in the aligned scenario, with a perfect simulated reviewer). | `reports/simulation/policy_comparison.md` |

## Negative and surprising findings (reported, not hidden)

- The original prototype's headline cross-validation score (0.629) does not reproduce; its rules baseline beats its ML model on every randomized fold assignment (`reports/v2/synthetic_repeated_cv.md`).
- The most accurate model had the worst probabilities before calibration (ECE 0.175 vs 0.034 for TF-IDF + LR).
- Under the Phase 3 illustrative costs, no relevance-only exclusion policy beat keeping every pair. Relevance alone did not justify exclusions.
- In simulation, excluding terms because they look irrelevant (keyword or uncalibrated model) was no better than excluding nothing.
- A confidence-ranked review queue catches few errors: a 10% queue caught about 11% of DistilBERT's errors.
- The drift monitor's alerts did not track accuracy: two shifts that raised major alerts changed macro F1 by only +0.031 and +0.005.

## Added after the independent review (2026-12-17)

- Readable real-data report with per-class scores, confusion matrices, Brier and ECE: `reports/results_summary.md` (no new test-set evaluation).
- Simulator metrics wasted spend, profitable sales missed and wrong-block rate; a calibrated relevance-only baseline (it halves the damage of the uncalibrated one but still does not beat never blocking); threshold sensitivity. The re-run reproduced all 233 previously published values exactly.
- A genuine model failure in the demo ("red onions fresh") and a description of how demo examples were screened: `docs/demo_examples.md`.

## What was not done

Multiple training seeds; a public deployment (Hugging Face Space prepared, not deployed); DistilBERT CPU latency measurement; stress tests for sudden conversion shifts and new products; any test on real advertising data. No real-world savings are claimed.
