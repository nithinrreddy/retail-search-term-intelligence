# Experiment Protocol: SearchGuard AI

Version 1.0, 2026-12-14. This protocol is written before any ESCI model is trained. Any later change is recorded in the change log (§12) with its date and reason, **before** the affected final-test numbers are computed.

## 1. Research question and hypotheses

**Question.** Can calibrated semantic relevance models combined with statistical estimates of advertising performance improve simulated advertising decision utility, while protecting valuable traffic, compared with keyword-based and conventional ML decision policies?

The question has two halves that are tested on **different data** and must never be merged into one number:

| Hypothesis | Tested on | Supported only if |
|---|---|---|
| H1. Pairwise neural relevance models (sentence-embedding classifier, DistilBERT cross-encoder) classify ESCI query–product pairs better than lexical baselines (keyword overlap, BM25, TF-IDF + LR). | ESCI locked test (real human judgements) | Paired, query-grouped 95% bootstrap interval for the macro F1 difference excludes 0 |
| H2. The gain in H1 holds for products unseen in training. | ESCI unseen-product experiment | Same rule, on the product-disjoint evaluation set |
| H3. Calibrated probabilities reduce calibration error; temperature scaling does so without changing any prediction. | ESCI calibration split (fit) and locked test (report) | ECE and multiclass Brier paired intervals exclude 0 in favour of calibration. For temperature scaling, a test verifies that argmax predictions are identical before and after (it rescales logits by one positive constant). For any other method, the accuracy and macro F1 changes are reported, and "accuracy preserved" is claimed only if the lower bound of the paired 95% interval is above the non-inferiority margin of −0.005 (absolute), fixed here before any calibration result exists. An interval that merely contains 0 is reported as "inconclusive", not as "no loss". |
| H4. A calibrated, cost-sensitive policy with a review option achieves higher net simulated utility than keyword and fixed-threshold policies, without more wrongful exclusions of valuable traffic. | Synthetic advertising simulator only | Holds in the majority of scenarios, with intervals across repeated trials; scenarios where it fails are reported |

A null or negative result for any hypothesis is a valid outcome and is reported (§11).

## 2. Benchmarks are kept separate

| ID | Benchmark | Labels | Role | May be modified? |
|---|---|---|---|---|
| B0 | Synthetic v1 (108 training pairs, 54 representative, 36 challenge holdout) | relevant / uncertain / unrelated | Historical baseline and regression test | **No.** Files frozen; results reproduced, not re-tuned |
| B1 | ESCI, English locale | Exact / Substitute / Complement / Irrelevant | Real-world relevance evaluation (H1–H3) | Only through the documented ingestion pipeline |
| B2 | Advertising simulator v2 | Latent true relevance and commercial value | Decision-policy evaluation (H4) | New data per seed; config versioned |

Rules:

- B0 labels are **not** mapped onto ESCI labels. "Uncertain" merges "too broad" and "competitor brand" (audit F17), and neither maps cleanly to Substitute or Complement.
- Binary views of ESCI are allowed only as clearly named secondary analyses, defined here once:
  - *E-vs-rest*: Exact = 1, others = 0.
  - *Acceptable*: Exact or Substitute = 1; Complement or Irrelevant = 0.
- No table or chart combines B1 and B2 numbers. B2 results are always labelled "simulated".

## 3. ESCI data and splits

**Source (verified 2026-12-14 against the original files).** Amazon Shopping Queries Dataset (Reddy et al., 2022, arXiv:2206.06588), repository `amazon-science/esci-data`, pinned to commit `7916cdf6ab75a462e77f20ab40428a10923998d5`. The LICENSE file at that commit is Apache License 2.0 (SHA-256 recorded in `searchguard/esci/source.py` and the manifest). Both Parquet files are verified against the SHA-256 object ids in the repository's Git LFS pointers.

**Published facts used for sanity checks.** The repository README (Table 1, small version) gives English train 20,888 queries / 419,653 judgements and test 8,956 queries / 181,701 judgements. The ingestion pipeline recomputes these and they match exactly (manifest check `counts_match_readme_table1`).

**Questions answered from the files:**
1. *Is the released `test` split the paper's public test?* No. The paper's public test has 4,477 English small-version queries; the released `test` split has 8,956, matching the README's combined test. The released `test` is therefore treated as public plus private test. It is the locked benchmark; results are not comparable with leaderboard numbers computed on the public part only.
2. *Are train and test product-disjoint?* No. 34,756 of the 164,900 products in the English small test split also occur in its training split (manifest `filtered_counts`).

**Working subset.** English (`product_locale == "us"`), small version (`small_version == 1`) first, because it is the Task 1 ranking set with official candidate lists. Scale is a config value (`fraction_of_train_queries`); sampling is by `query_id` with a fixed seed, so query groups are never cut. The large version is optional and later.

**Splits.**

| Split | Built from | Unit | Use |
|---|---|---|---|
| `train_fit` | official train | query_id | Fitting models |
| `dev` | official train, 10% of query_ids | query_id | Model selection, hyperparameters, early stopping, thresholds |
| `calib` | official train, 10% of query_ids, disjoint from dev | query_id | Calibration fitting, review-policy thresholds |
| `test_locked` | official test, untouched | query_id | One final evaluation per final model |
| `unseen_product_*` | separate experiment (below) | product_id | H2 only |

**Unseen-product evaluation (revised 2026-12-14 after a measured confound).**
- *Product-disjoint experiment, as first specified:* seeded 10% of training-pool products held out; evaluation = pairs with a held-out product; training = all other pool pairs. It is implemented and reported, but it is **not** used as evidence of product generalisation. Every evaluation query also appears on its training side, and a query-only model scores macro F1 0.511 there versus 0.305 on dev (`reports/esci/generalisation_dev.md`). The experiment rewards memorising each query's label pattern.
- *Primary measurement:* `dev` is query-disjoint from `train_fit` by construction. Slicing `dev` by whether each pair's product occurs in `train_fit` gives pairs unseen on **both** query and product, at no extra cost and without touching test.
- `test_locked` is never used for this analysis.

## 4. Leakage controls

| Leakage type | Control | Enforced by |
|---|---|---|
| Query | Every split is assigned by `query_id`; no query in two splits | pytest on split files |
| Exact normalised duplicates | Normalised query text (`clean_text_v2`: Unicode NFKC, lowercase, punctuation removed, **digits and units kept**) must not cross train_fit/dev/calib/test. Train-side splits are assigned per normalised text. If a training query's normalised text equals any official test query's, the **training** query (all its pairs) is removed and counted. Official test observations are never moved, dropped or altered. | pytest (`test_no_normalised_query_text_shared_across_splits`, `test_official_test_split_is_complete_and_untouched`); manifest `split_report` |
| Near-duplicates | Measured, not removed: an O(n) token-set key (same words, any order) is compared across train-side and test, and the count is reported. An all-pairs similarity search is not run; it would be considered only if the measured count were large. | manifest `train_queries_tokenset_near_duplicate_of_test_kept` |
| Product | Only claimed in the unseen-product experiment | pytest: zero product overlap there |
| Preprocessing | Vectorisers, BM25 statistics, scalers, tokenizers' learned vocabularies and calibrators are fitted on the fitting split only, inside a pipeline | Code structure plus a test that refitting on dev changes nothing in saved train artifacts |
| Tuning | Hyperparameters, thresholds and model selection use dev only; calibration uses calib only | Loader refuses `test_locked` unless `--final-eval` is passed; final runs are logged |
| Temporal | ESCI has no timestamps, so no temporal claim is made. In the simulator, policies are evaluated on periods after the ones whose data they used | Simulator design (§9) |
| Repeated peeking | A final model is evaluated on `test_locked` once. Any re-run after a change is logged in §12 with the reason | Run registry |

## 5. Models and comparability

Models are added in this order, each compared with the previous ones before the next is built:

1. Keyword overlap (generalises the B0 rules baseline).
2. BM25 (per query, scored over its candidate products).
3. Word and character n-gram TF-IDF with logistic regression (query and product text as separate feature blocks, plus overlap features).
4. Pretrained sentence embeddings with a trained classifier on the pair (for example `[q, p, |q−p|, q·p]`).
5. Fine-tuned DistilBERT cross-encoder on `[CLS] query [SEP] product text [SEP]`.
6. A small ensemble only if a paired, query-grouped dev interval shows that it adds something.

Pretrained models are cited with their model card and license, recorded in the run registry.

**Ranking scorers vs classifiers.** Keyword overlap and BM25 produce scores, not classes. They are compared:
- on ranking metrics (§6) using the official candidate sets, where all models can produce a score (classifiers use expected gain: Σ P(class) × gain(class));
- on classification metrics only after a mapping from score to class has been learned on `dev` (for example ordinal thresholds), and that mapping is reported as part of the model.

## 6. Metrics

**Classification (4-class, primary = macro F1).** Macro F1, weighted F1, per-class precision and recall, MCC, confusion matrix (counts and row-normalised).

**Probabilistic.**
- Multiclass Brier score: `BS = (1/N) Σ_i Σ_k (p_ik − y_ik)²`, with y one-hot over K = 4 classes. Range 0 to 2.
- Expected calibration error (top-label): 15 equal-mass bins; `ECE = Σ_b (n_b / N) |acc_b − conf_b|`. Classwise ECE is also reported. The binning is fixed here and not tuned.
- Log loss.

**Ranking (per query, averaged over queries).** Gains were checked against the original sources (2026-12-14), and the sources disagree:
- The paper and the KDD Cup setting (as restated by later work evaluating the same task) use Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0.0. **These are the primary gains.**
- The released ranking script (`ranking/launch-predictions-task1.sh` with `prepare_trec_eval_files.py`) maps E→4, S→2, C→3, I→1 and calls trec_eval with `ndcg.1=0,2=0.01,3=0.1,4=1`, i.e. Substitute 0.01 and Complement 0.1. This is reported as a sensitivity column, not used for decisions.

The script computes nDCG over the full candidate list with trec_eval flags `-c -J`. This project reports full-list nDCG (primary) and nDCG@10, with discount 1/log2(rank + 1) and ties broken by product_id. Queries with zero ideal DCG are reported both excluded and counted as 0. The trec_eval tie-breaking rule has not been verified, so scores are not claimed to equal trec_eval output digit for digit.

**Cost.** Training time, model size on disk, CPU latency per pair (median and p95, batch size 1 and 32), throughput, and the hardware they were measured on.

**Slices** (evaluated, never tuned on): brand mismatch, numeric or model-number mismatch, likely typos, synonym (low lexical overlap but Exact), informational wording, hard negatives (high lexical overlap but Irrelevant). Each slice records how it was identified (rule, list or annotation) and its size. A slice under 100 pairs or 30 queries is reported as descriptive only.

## 7. Uncertainty and how comparisons are decided

- **Unit of resampling = query.** Pairs within a query are dependent. Bootstrap resamples query_ids with replacement (2,000 resamples, fixed seed) and recomputes the metric on all their pairs.
- **Paired comparisons.** "A beats B" requires the 95% interval of (metric_A − metric_B), computed on the **same** resampled queries, to exclude 0. Otherwise the result is reported as "no detectable difference".
- **Multiple comparisons.** The primary comparison per hypothesis is named in advance (H1: best neural vs best lexical on macro F1). Other comparisons are labelled exploratory.
- **Small benchmarks (B0).** Use repeated grouped CV (for example 20 × 5-fold) and row-level paired bootstrap on the holdouts. Never report a single CV run. Each repetition must use a **genuinely different randomised assignment of groups to folds** (`searchguard.evaluation.grouped_cv.randomized_group_kfold`, seeded per repetition, tested to give different assignments and never split a group). Repeating a deterministic splitter such as `GroupKFold` without shuffling just repeats one split and is not allowed. The spread across repetitions is reported as fold-assignment variability, not as a confidence interval.
- **Seeds.** Neural models are trained with at least 3 seeds where compute allows; seed variance is reported next to bootstrap intervals.

## 8. Calibration and selective prediction

- Calibrators are fitted on `calib` only: none (baseline), temperature scaling (one scalar, fitted by NLL), and vector scaling or isotonic one-vs-rest as an alternative. The choice of alternative is justified by `calib` size.
- Reported on `test_locked`: ECE, classwise ECE, Brier, log loss, reliability diagrams, accuracy and macro F1. Temperature scaling divides all logits by one positive scalar, so it cannot change the argmax; a unit test asserts identical predictions. Other methods follow the non-inferiority rule in H3 (margin −0.005, fixed in advance).
- Scope for the initial release: temperature scaling only. Vector scaling and isotonic calibration are extensions.
- **Selective prediction.** Confidence = calibrated max probability (also report margin). Risk–coverage curves and area under them. Review thresholds are chosen on `calib` for a stated review budget (for example 10% of pairs), then applied unchanged to test.
- **Miscalibration harm demonstration.** Compare decision utility (§9 costs) of a more accurate but miscalibrated model against a less accurate but calibrated one. If no such pair arises naturally, construct it with a stated, labelled transformation; it is reported as an illustration, not a finding.

## 9. Advertising simulator v2 and decision policies (B2)

**Design rule that fixes audit F4.** The simulator does **not** draw metrics from ranges keyed on the label. Each query–product pair has:
- true relevance r (an ESCI label, or a model-independent draw);
- a latent commercial value v, with correlation to relevance controlled by ρ;
- query popularity (heavy-tailed), product attractiveness, price and margin, seasonality, competition intensity (affects CPC and impression share), and conversion propensity.

Impressions, clicks, orders and sales are generated from these through Poisson/Binomial processes with overlapping distributions across relevance classes.

**Scenarios.** At least three: relevance and value strongly related (high ρ); weakly related; divergent (for example Substitute and competitor-brand queries convert well; some Exact informational queries do not).

**Leakage and realism checks (replaces the earlier "near majority baseline" gate).** Advertising behaviour may legitimately carry information about relevance, so a metrics-only classifier is *not* required to perform near chance. Instead, before any policy is compared, each scenario must pass:
1. *No deterministic label leakage.* No observed field, or simple function of one (for example a range keyed on the label), determines the relevance label. Tested by checking that within-label and between-label distributions of every observed metric overlap. The share of terms whose observed metrics fall in a region populated by a single label is reported; zero-impression and zero-click terms are excluded from that check.
2. *No artificially separable distributions.* The metrics-only classifier's macro F1 is reported per scenario, together with the value implied by the simulator's own generating parameters, so readers can see how much separability was put in by assumption.
3. *No oracle information.* Fields used for evaluation only (true relevance, latent commercial value, future-period outcomes) are written to separate tables that the policy code cannot import; a test asserts the policy interface receives only the allowed columns.
4. *Sensitivity.* Policy rankings are re-computed while varying the relevance–value correlation, noise levels, popularity skew and prior strength. Conclusions that flip within plausible ranges are reported as fragile.

**Information available to policies.** Every policy receives the same inputs: query and product text, model relevance probabilities (calibrated or not, depending on the policy), and observed metrics from past simulated periods only. No policy sees true labels, latent commercial value or future outcomes; those are used only to score decisions. Costs and the review budget are identical across policies and fixed in the scenario config before policies are compared.

**Accounting without double counting.** Each term-period outcome is counted once:
- net utility = Σ over retained traffic of (contribution − spend) − Σ over reviews of review cost;
- an excluded term's foregone contribution enters as lost utility only through not being in the retained sum;
- "wasted spend avoided" and "valuable conversions lost" are reported as diagnostics that decompose that same net utility, not added to it.

**Metric definitions.** CTR = clicks / impressions, CVR = orders / clicks, CPC = spend / clicks, CPA = spend / orders, ROAS = sales / spend, contribution = sales × margin − spend. Undefined values are NaN, not 0. Aggregates are ratios of sums. Missing sales with orders > 0 are flagged as missing, not imputed as 0.

**Bayesian CVR.** Beta-Binomial with a prior fitted on training periods (empirical Bayes, by category) and posterior intervals per search term. "Insufficient evidence" is triggered by posterior width, not by an arbitrary click count.

**Policies.**
1. No exclusion.
2. Keyword-based exclusion.
3. Fixed-threshold ML exclusion (uncalibrated, 0.5).
4. Calibrated cost-sensitive exclusion (expected cost minimisation).
5. Risk-aware policy with human review under a review budget.

**Costs** (config parameters with stated defaults, varied in sensitivity analysis; never presented as real figures): cost of retaining unproductive spend, loss from excluding a term that would have converted (lost contribution), cost per manual review.

**Recommendations.** Retain; candidate for exclusion (with scope: exact-match negative keyword vs phrase or broader rule, stated explicitly); suggest growth opportunity; human review; insufficient evidence. Competitor-brand and Substitute queries are never auto-excluded; at most they become "human review".

**Evaluation.** Same scenarios and seeds for every policy; at least 200 repeated trials per scenario. Report net simulated utility, spend removed, **wrongful exclusions of valuable traffic** (count and lost contribution), and review workload, each with intervals. Policies use data from earlier simulated periods and are scored on later periods. Sensitivity analysis covers costs, ρ, popularity skew and prior strength; stress tests cover sudden CVR shifts and new products. No causal or real-world savings claims are made.

**As implemented in v1 (2026-12-16; `configs/simulation_v1.yaml`, `src/searchguard/simulation/`).** Where the implementation differs from the plan above, the difference is stated here rather than hidden:
- Relevance–value correlation is set per scenario through class-level CTR/CVR base rates and lognormal noise, not one ρ parameter. The sensitivity grid varies CVR noise (×0.5, ×2), which weakens or strengthens that link, plus prior strength, popularity, review cost and price.
- "Insufficient evidence" uses a fixed minimum of 5 history clicks, not posterior width. Not changed after results were seen.
- The empirical-Bayes prior is by predicted relevance class (NNLS of orders on clicks × calibrated probabilities), not by product category.
- ESCI has no competitor-brand field. Exact and Substitute probability stands in for "valuable traffic to protect": the risk-aware policy never auto-excludes a term with P(E)+P(S) ≥ 0.5 and routes it to review. The plain cost-sensitive policy (policy 4) has no such protection and does auto-exclude some Exact/Substitute terms; this is reported.
- Two baselines were added after the first full run, because the comparison needed them to be fair (see change log): a model-free performance rule (≥ 10 clicks and no orders) and the Bayesian rule with a pooled prior that ignores the relevance model. Neither changed any existing policy or threshold.
- Stress tests for sudden CVR shifts and new products were not run (future work).

## 10. Engineering and reproducibility

- Every run reads a YAML config and writes a run record: git commit, config hash, data manifest fingerprint, seeds, library versions, hardware, wall time, and the paths of the predictions written.
- Data and model checkpoints are not committed. Download and artifact-loading commands are documented; checksums are verified on load.
- Saved models record the library versions used to create them; loading with a different major or minor scikit-learn version raises a clear error.
- Development runs on CPU with small configs; the same code uses a GPU when available. Results state which was used.
- Tests run in CI on every pull request.

## 11. Reporting rules

- Every reported number is generated by a committed command; reports are written by code, not typed.
- Each result states: benchmark (B0, B1 or B2), split, n (pairs and queries), interval, and seed count.
- Implemented and measured results are kept separate from proposed work.
- Negative and null results get their own section in the evaluation report.
- The words "savings", "ROI" and "production" are not used for B2 results without the qualifier "simulated".
- Resume bullets quote only numbers present in a generated report.

## 12. Change log

| Date | Change | Reason | Test results seen before the change? |
|---|---|---|---|
| 2026-12-14 | Version 1.0 written | Phase 0 audit | No ESCI results exist yet |
| 2026-12-14 | v1.1, reviewer corrections: (1) never move test observations, remove conflicting training queries instead; (2) exact normalised duplicates vs measured near-duplicates, no all-pairs search; (3) H3 non-inferiority margin −0.005 and argmax-invariance test for temperature scaling; (4) simulator gate replaced by leakage/realism checks; (5) policies see no oracle or future information, identical inputs and costs, no double counting; (6) repeated grouped CV must randomise group assignments; (7) gains, license and splits verified against sources | Review of v1.0 | No |
| 2026-12-14 | Released `test` identified as public + private test; product overlap measured; gain conflict between paper and released script documented | Source verification during ingestion | No |
| 2026-12-14 | Unseen-product experiment demoted to a diagnostic; dev sliced by product novelty becomes the primary product-generalisation measure | Measured query-overlap confound on **training-side data only** (`generalisation_dev.md`) | No: decided on dev before the locked-test run; the locked-test run did not include this analysis |
| 2026-12-14 | Initial-release scope: one seed for development; temperature scaling only; strict combined query-and-product experiment, extra calibrators, ensembles, multilingual are extensions | Five-day deadline | No |
| 2026-12-15 | Phase 3 rules fixed in `configs/calibration_v1.yaml` before any calibration result: temperature scaling primary; vector scaling included as the declared extension (reason: class-weighted training shifts class priors, which one temperature cannot remove), judged by the H3 non-inferiority rule; review budget 10% with the threshold set on calib; illustrative keep/exclude/review costs | Phase 3 start | No calibration results existed. Uncalibrated test metrics were already known from Phase 2 |
| 2026-12-16 | No change after the calib-stage results (temperature kept primary; vector scaling reported, not adopted) | Calib stage showed vector scaling lowers macro F1 for every model | No |
| 2026-12-16 | Simulator economics revised before the full run: CPC median 0.80 → 0.60, price median 30 → 45, margin 0.30 → 0.35 (old price kept as a sensitivity variant) | A 3-world smoke test showed the break-even CVR (8.9%) above every class's base CVR, so 84–95% of terms, including most Exact ones, lost money. That made "exclude almost everything" right by construction | Yes, smoke-test policy results were seen (3 worlds). No policy, threshold or cost was changed |
| 2026-12-16 | Added two baselines after the first full 200-world run: model-free performance rule (≥ 10 clicks, 0 orders; threshold chosen as a common heuristic, not tuned) and Bayesian CVR with a pooled prior (ablation of the relevance model) | The first run compared Bayesian policies that use performance data with relevance-only baselines that do not, so it could not show what the relevance model contributes | Yes. Result: the relevance-informed prior adds nothing measurable over the pooled prior (reported as a negative finding). No existing policy changed |
| 2026-12-16 | Phase 5 serves TF-IDF + LR (temperature-scaled) instead of DistilBERT; Phase 6 dashboard dropped from the initial release | DistilBERT weights are only in the author's Google Drive and need a GPU-sized image; one-day deadline | No effect on any reported metric |
| 2026-12-17 | Simulator report extended: metrics wasted spend, profitable sales missed, incorrect-blocking rate, absolute intervals; new baseline "relevance-only, calibrated P(I) ≥ 0.5"; threshold sensitivity (min clicks 3/10/20, protection 0.3/0.7, block 0.8/0.95, review 0.6/0.8, prior 10/200) | Independent review asked for these metrics, a calibrated relevance-only baseline and threshold sensitivity | Yes, earlier simulation results were known. Thresholds in the main policy unchanged; the re-run reproduced all 233 previously published values exactly |
