# Phase 0 Audit: Retail Search Term Intelligence

Audit date: 2026-12-14. Scope: every file in the repository as received (7 source files, 7 data files, 4 reports, 2 model files, 1 doc, requirements.txt, .gitignore).

**Bottom line.** The synthetic data generator, the rules baseline and both holdout evaluations reproduce exactly. The headline cross-validation result for the ML model (macro F1 0.629) does **not** reproduce from the committed code under any setting tested. On this 108-row dataset, the CV score depends more on how the folds happen to be drawn than on the modelling choices. The ML model also fails completely on a product it has not seen: it predicts `unrelated` for every row. The simulated advertising metrics are generated directly from the relevance label, so they alone recover the label with macro F1 0.89. Any decision policy evaluated on them would be circular. These four facts set the order of the roadmap.

Every number below is produced by one command (see "Reproduce this audit"). Nothing in `data/`, `models/` or the original `reports/` files was modified; their SHA-256 hashes were checked before and after.

## 1. Reproduction of the reported results

| Evaluation | Model | Reported | Reproduced, scikit-learn 1.9.1 (pinned) | Reproduced, scikit-learn 1.5.2 (built the saved model) |
|---|---|---:|---:|---:|
| Grouped 5-fold CV, macro F1 | Rules | 0.769 | 0.769 | 0.769 |
| Grouped 5-fold CV, macro F1 | BoW + LR | 0.629 | **0.596** | **0.573** |
| Representative holdout (54 rows) | Rules | 0.506 | 0.506 | 0.506 |
| Representative holdout (54 rows) | BoW + LR | 0.550 | 0.550 | 0.550 |
| Challenge holdout (36 rows) | Rules | 0.198 | 0.198 | 0.198 |
| Challenge holdout (36 rows) | BoW + LR | 0.447 | 0.447 | 0.447 |

- The synthetic data regenerates byte-for-byte (`products.csv`, `search_terms.csv`, `search_term_labels.csv`, `search_terms_clean.csv`).
- Re-running `modeling.py` under 1.5.2 produces a saved model with the same vocabulary and coefficients as the committed one, and `evaluate_holdout.py` then rewrites both holdout reports byte-for-byte.
- The holdout numbers reproduce under both versions because the final model is refit on all 108 rows, so fold assignment does not affect it.

## 2. Findings

Severity: **High** = invalidates a reported conclusion or blocks reproduction; **Medium** = biases results or will break a later phase; **Low** = hygiene.

| ID | Severity | Finding | Evidence | Consequence | Fix in |
|---|---|---|---|---|---|
| F1 | High | The reported CV result for BoW + LR (0.629) does not reproduce, and CV on 108 rows is dominated by fold-assignment noise. | Current code gives 0.596 (1.9.1) or 0.573 (1.5.2). Over 50 random grouped fold assignments: mean 0.555, sd 0.036, range 0.471 to 0.616; **none** reach 0.629. Changing only the near-duplicate threshold moves the score from 0.547 (0.80) to 0.617 (0.85). | The CV table cannot support "Rules beats ML in CV" or any model ranking without repeated CV and intervals. | M1 |
| F2 | High | `text_cleaning.py` downloads NLTK data at import time. Offline, the import raises `LookupError` and `modeling.py` crashes before training. | Reproduced offline. `modeling.py` and `evaluate_holdout.py` only use `clean_text()`, which needs no NLTK resource. | Not runnable in CI, Docker or offline graders. | M1 |
| F3 | High | `requirements.txt` is not the environment that produced the results. | Pins scikit-learn 1.9.1; the committed model was pickled by 1.5.2 (`InconsistentVersionWarning`). File is UTF-16 LE with BOM and CRLF; pip reads it, but `grep`, `diff` and GitHub's dependency graph do not. It also pins packages nothing imports (spaCy + model wheel URL, LIME, Streamlit, Plotly, scikit-image). | A fresh install cannot recreate the reported numbers; pickles are version-fragile. | M1 |
| F4 | High | The ad-metric generator samples CTR, CVR and CPC from ranges chosen by the relevance label. | CTR ranges do not overlap: relevant 0.030 to 0.078, uncertain 0.020 to 0.050, unrelated 0.000 to 0.018. Logistic regression on CTR/CVR/CPC alone, no text: macro F1 **0.890**. | Any policy result on these metrics is circular: performance would "confirm" relevance because relevance generated performance. | Phase 4 (new simulator; keep the old data as history) |
| F5 | High | The model does not learn query–product matching; it memorises words per product. | Leave-one-product-out CV: predicts `unrelated` for all 108 rows, macro F1 0.167, MCC 0.000. | Unusable for new products, which a real retail-media tool sees constantly. Motivates a product-disjoint experiment on ESCI and pairwise models (cross-encoder). | Phase 1–2 |
| F6 | Medium | `clean_text()` deletes all digits. | "ProBlend 900W Blender" becomes "problend w blender"; "Glow Vitamin C Serum 30ml" becomes "glow vitamin c serum ml"; "gaming chair under 200" becomes "gaming chair under". 8 of 198 benchmark queries and 2 of 6 product titles contain digits. | Model-number, size and wattage mismatches become invisible. This matters far more on ESCI. | M1 (versioned new cleaner; old one kept for reproduction) |
| F7 | Medium | Missing `attributed_sales` is filled with 0 ("missing sales = no sales"). | 3 rows are missing sales; 2 of them record orders (4 orders in total: "chair" 3, "apexor gaming chair" 1). Their ROAS becomes 0. | Profitable terms look unprofitable; a negative-keyword policy would wrongly target them. | Phase 4 |
| F8 | Medium | Undefined ratios are stored as 0. | The zero-impression row ("stride pro") gets CTR, CVR, CPC and ROAS of 0. CVR is also 0 whenever clicks are 0. | "No data" and "zero performance" become indistinguishable. Averaging row ratios then mixes them. | Phase 4 (NaN + ratio of sums) |
| F9 | Medium | Near-duplicate detection is lexical, O(n²) and threshold-sensitive. | `SequenceMatcher` over all pairs; 8 near-duplicate pairs at 0.92. Threshold changes move CV by up to 0.07 (F1). The holdout leakage check only compares within the same product (re-checked across products: 0 near-duplicates, so the holdouts are clean). | Fine for 108 rows; will not scale to ESCI (more than 400k pairs). It also misses paraphrases. | Phase 1 (ESCI uses its own query-grouped splits) |
| F10 | Medium | The rules baseline is partly circular with the labelling rules. | Labels follow "does the query name the product type?"; the rule counts word overlap with title + category. The report already acknowledges this. | CV 0.769 for rules measures agreement with the labelling heuristic, not relevance quality. | Interpretation only |
| F11 | Medium | Holdout sets are too small to separate the models on ordinary queries. | Representative: ML minus rules = +0.044, 95% bootstrap CI −0.109 to +0.199 (29% of resamples ≤ 0). Challenge: +0.250, CI +0.099 to +0.387. | "ML beats rules on representative data" is not supported. "ML beats rules on these hand-picked hard cases" is supported, for this set only. | Reporting rule (protocol §7) |
| F12 | Medium | The committed CV report contradicts itself. | Notes say TF-IDF + NB "collapsed… (MCC = 0.0)"; the table shows 0.019. Notes say BoW + NB "did better"; the table shows a lower MCC (−0.078 vs 0.019). The current code gives MCC 0.000 for TF-IDF + NB, so the notes match a newer run than the table. | The table is stale relative to the code and notes. | M1 |
| F13 | Medium | No tests, no CI, and paths are relative to the working directory. | No `tests/`. `Path("data")` works only when run from the project root. | Regressions (like F2) go unnoticed. | M1 |
| F14 | Low | Documentation references files that do not exist. | No `README.md` (referenced by the generator). `docs/holdout_labeling_guide.md` is referenced by `evaluate_holdout.py` and the holdout report but missing. A "dashboard" and "LIME" are referenced but not implemented. | Misleading to a reviewer. | M1 |
| F15 | Low (checked, correct) | Probability class ordering. | `cross_val_predict` returns sorted class order, and the code re-indexes to `LABELS`. Holdout uses `pipeline.classes_`. Both are correct. `label_encoder.joblib` is saved but never used. | No bug today; implicit and fragile. Add a test. | M1 test |
| F16 | Low | Model selection and reporting share the same CV predictions. | The best of 4 pipelines is chosen on the CV scores that are then reported. | Mild optimistic bias; small with 4 candidates. | Protocol §4 |
| F17 | Low (design) | `uncertain` merges two meanings: "too broad" and "competitor brand". | Labelling rules, step 2. | Cannot be mapped onto ESCI's Substitute/Complement without loss. Keep the benchmarks separate. | Protocol §2 |

### What is already good and should be kept

- Labels are judged per query–product pair, not per query. This matches how ESCI is built.
- The holdout sets were labelled after training, and challenge types are stored separately so they cannot leak into labelling.
- Grouped CV to keep near-duplicates together is the right instinct; it needs repetition and intervals (F1), not removal.
- Seeds are fixed and the generator is fully deterministic.
- Referential integrity holds: every search-term row has exactly one label and a known product.
- The existing notes already admit circularity and small-sample limits. That honesty is a strength in interviews.

## 3. Completed-versus-pending inventory

| Capability | Status | Note |
|---|---|---|
| Six fictional products, 108 labelled pairs | Implemented, reproduced | Byte-identical regeneration |
| 54 representative + 36 challenge holdout rows | Implemented, reproduced | Labels by one annotator (author) |
| Data quality checks (nulls, duplicates, impossible counts) | Implemented, with defects | F7, F8; no schema validation |
| CTR, CVR, CPC, ROAS | Implemented, with defects | Zeros for undefined values; no CPA or margin |
| Rules relevance baseline | Implemented, reproduced | Circular with labels (F10) |
| BoW / TF-IDF + LR / NB | Implemented | CV table not reproduced (F1) |
| Grouped 5-fold CV | Implemented, single fold assignment | Needs repeats + CIs |
| Macro F1, MCC, precision, recall, ROC-AUC | Implemented | No per-class report, no probabilistic metrics |
| Saved pipeline | Implemented | Version-fragile pickle (F3) |
| Challenge-set analysis by type | Implemented, reproduced | n = 6 to 12 per type: descriptive only |
| README, dataset card, model card | Not started | |
| Tests, CI, config files | Not started | |
| Real-world data (ESCI) | Not started | Phase 1 |
| Calibration, abstention | Not started | Phase 3 |
| Non-circular ad simulator, Bayesian CVR, policies | Not started | Phase 4 |
| API, Docker, monitoring | Not started | Phase 5 |
| Dashboard | Not started (referenced in code comments) | Phase 6; only after Phases 2–4 work |

## 4. Prioritised roadmap with acceptance criteria

Order follows dependency and risk: reproducibility first, then real data, then models, then decisions. The dashboard comes last because it only displays results that must already be trustworthy.

### M1 — Reproducible baseline harness (the smallest meaningful milestone)

**Why first:** every later claim compares against these baselines. Today one of the four headline numbers cannot be reproduced, and training crashes offline. Fixing that is cheap (about 1 to 2 days) and protects everything after it.

Scope:
1. Lazy NLTK loading: no network access at import; a clear error only if `tokenize()` is actually called without the resource.
2. UTF-8 `requirements.txt` split into `requirements.in` (direct dependencies only) and a lock file generated from it. Remove packages nothing imports. Record the scikit-learn version inside every saved model artifact and check it at load time.
3. `configs/synthetic_v1.yaml` holding seeds, fold count, duplicate threshold and the number of repeated fold assignments.
4. Repeated grouped CV (for example 20 × 5-fold) reporting mean, sd and a percentile interval, plus paired differences between models on the same folds.
5. A versioned cleaner (`clean_text_v2`) that keeps digits and units, while `clean_text` v1 stays available so the historical numbers can be reproduced.
6. pytest suite: lazy import, probability column order, label order, cleaner keeps "900w", no holdout term appears in training (same and cross product), rules baseline deterministic.
7. GitHub Actions workflow running the tests and `audit/phase0_audit.py` on CPU.
8. New results written to `reports/v2/`. The original `reports/*.md|csv` stay untouched, with a short `reports/README.md` explaining that they are historical and why the CV table does not reproduce.
9. Write `README.md`; correct or remove references to missing files.

Acceptance criteria:
- `pip install -r requirements.txt && pytest && python audit/phase0_audit.py` passes in a fresh environment with no network after installation.
- The four holdout numbers still reproduce exactly with the v1 cleaner.
- Every model comparison in `reports/v2/` shows an interval, and every claim of "A beats B" cites a paired interval that excludes 0.
- CI is green on a pull request.

### Phase 1 — ESCI ingestion and splits

Acceptance criteria:
- One command downloads, verifies checksums, converts to Parquet and loads into DuckDB; running it twice changes nothing (idempotent, checked by manifest hash).
- The manifest records the source commit, license text hash, row counts per split and locale, and the filters applied. All counts in the docs are copied from the manifest, not typed.
- Tests prove: no `query_id` appears in both train and the locked test split; dev and calibration splits are carved from train by `query_id`; the unseen-product experiment has zero product overlap between its train and evaluation sides, and its size after filtering is reported.
- The official test split is never read by any training, tuning or calibration code path (enforced by a test that the loader refuses it unless `--final-eval` is passed).

### Phase 2 — Relevance models

Acceptance criteria:
- Each model (keyword overlap, BM25, TF-IDF + LR, sentence embeddings + classifier, DistilBERT cross-encoder) has a config, a seed, saved predictions on dev, training time, model size and CPU latency per pair.
- Classification metrics on the locked test are reported once per final model, with query-grouped bootstrap intervals. Ranking metrics (nDCG with the official gains) are computed on the official candidate sets.
- Slice results for brand mismatch, numeric mismatch, typos and synonyms state how each slice was identified and its size.
- An ensemble is kept only if a paired, query-grouped interval on dev shows a gain.

### Phase 3 — Calibration and selective prediction

Acceptance criteria:
- Calibration is fitted on the calibration split only. Uncalibrated vs temperature scaling (and one more method) are compared on ECE, multiclass Brier and reliability diagrams.
- Risk–coverage curves and a review policy with an explicit review budget.
- At least one documented case, real or constructed with stated assumptions, where a more accurate but miscalibrated model gives lower decision utility.

### Phase 4 — Simulator and decision engine

Acceptance criteria:
- A new seeded simulator in which a classifier trained on its metrics alone cannot recover the label much better than the base rate in the "weakly related" scenario; this is reported, not assumed (the F4 test, re-run).
- Ratios are computed as sum over sum, undefined values stay NaN, and missing sales are not treated as zero.
- Beta-Binomial CVR posteriors; five policies compared on shared scenarios with repeated trials and intervals; net utility and wrongful-exclusion harm reported separately.

### Phases 5–7

API, Docker, monitoring, dashboard and portfolio materials follow `docs/experiment_protocol.md` §10. Acceptance criteria will be written when Phase 4 results exist, because the dashboard and API must expose decisions that are already validated.

## 5. Reproduce this audit

```bash
python -m venv .venv && source .venv/bin/activate
pip install "pandas==3.1.1" "numpy==2.5.5" "scikit-learn==1.9.1" "nltk==3.10.4" "joblib==1.6.0"
python audit/phase0_audit.py          # writes reports/phase0/audit_results.json and audit_summary.md
```

To reproduce the 1.5.2 column of section 1, repeat with `scikit-learn==1.5.2`. The fold-assignment test is then skipped, because `GroupKFold(shuffle=True)` needs 1.6 or later. Runtime is about 45 seconds on 2 CPU cores.

## 6. Concepts this audit relies on (interview preparation)

- **Why a CV number can fail to reproduce without any bug.** With 108 rows and 5 folds, each fold holds about 22 rows; moving a few rows between folds changes macro F1 by several points. Reporting one fold assignment as "the" score hides that variance. Fix: repeated CV and intervals. Likely question: *"Your CV said 0.63; why should I believe it?"*
- **Target leakage through a simulator.** If label → metrics in the generator, then metrics → label in the analysis is guaranteed. Likely question: *"How do you know your policy isn't just reading the answer key?"* Answer with the 0.89 test.
- **Group leakage vs distribution shift.** Grouping by near-duplicate query stops the model from scoring an almost identical query it has already seen. Grouping by product tests a different question: does it work on new products? Here those give 0.596 and 0.167. Interviewers like candidates who can name which split answers which business question.
- **Missing is not zero.** A missing sales value with 3 orders is unknown revenue, not zero revenue. A CTR with 0 impressions is undefined, not 0.
- **Ratio of sums vs mean of ratios.** Aggregate ROAS = total sales / total spend. Averaging row-level ROAS gives a 1-click row the same weight as a 1,000-click row.
- **Paired bootstrap for model comparison.** Resample the same rows for both models, so the interval is on the difference. Representative holdout: +0.044 with an interval that crosses 0, which means "no detectable difference".

## 7. Suggested commits

1. `audit: add reproducible Phase 0 audit script (read-only, writes reports/phase0)`
2. `docs: add Phase 0 audit and experiment protocol`

M1 then follows as small commits: `fix: lazy-load NLTK resources`, `build: UTF-8 requirements with lock file`, `eval: repeated grouped CV with intervals`, `test: add pytest suite and CI`, `docs: README and historical-report note`.
