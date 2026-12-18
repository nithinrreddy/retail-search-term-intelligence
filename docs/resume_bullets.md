# Resume bullets (verified)

Every number below comes from a generated report in this repository (source in brackets, not for the resume). Dollar figures from the simulator are labelled simulated; none is a real saving. Pick 3–4 bullets per application.

**Project line:** SearchGuard: retail search-term relevance and risk-aware ad decisions (Python, PyTorch, scikit-learn, DuckDB, FastAPI, Docker) | github.com/nithinrreddy/retail-search-term-intelligence

## Data Scientist

- Fine-tuned a DistilBERT cross-encoder on Amazon's ESCI shopping-queries dataset, reaching 0.464 macro F1 on a 181,701-pair locked test set, +0.095 [95% CI +0.088, +0.101] over a TF-IDF + logistic regression baseline. *[comparison_test_locked.md]*
- Found that the most accurate model had the least reliable probabilities, and cut its calibration error from 0.175 to 0.026 with temperature scaling (fitted on a separate split) without changing any prediction. *[calibration/test_locked.md]*
- Designed a Bayesian (Beta-Binomial) break-even rule for blocking ad search terms and tested it in a seeded simulator (200 worlds × 3 scenarios): it beat the common "10 clicks, no orders" heuristic in every scenario (simulated profit vs never blocking: +$8,540 vs +$1,308 per world, aligned scenario). An ablation showed the relevance model added no measurable profit, and this negative finding is reported. *[simulation/policy_comparison.md]*
- Used calibrated relevance to protect likely-relevant search terms from automatic blocking, cutting simulated profitable sales lost from 34 to 8 per world (assuming a perfect human reviewer, stated as a best case). *[simulation/policy_comparison.md]*
- Audited an earlier prototype and showed its headline cross-validation score (0.629) did not reproduce: 0.560 averaged over 20 randomized grouped folds, below a rules baseline. *[v2/synthetic_repeated_cv.md]*

## Machine Learning Engineer

- Built a FastAPI relevance and decision-support service serving fine-tuned DistilBERT or TF-IDF on CPU, with an interactive demo, an experiments page, batch-CSV and decision endpoints, input validation, reason codes and model versioning, plus a Dockerfile and 78 automated tests (59 run in GitHub Actions CI, which has no copy of the 1.1 GB dataset). *[tests/, .github/workflows/ci.yml]*
- Measured CPU inference at 7.3 ms median for one query–product pair and 14.5 ms for a 20-product query. The served model reproduces the training pipeline's probabilities exactly. *[serving/model_meta.json]*
- Built PSI-based drift monitoring and validated it on four deliberate shifts: no false alarm on unshifted data, and every injected shift detected. *[monitoring/drift_validation.md]*
- Enforced one-shot evaluation of a locked test set through a run registry and a code-level lock on the test split. *[run_registry.jsonl, esci/data.py]*

## Data Engineer

- Built an idempotent DuckDB + Parquet ingestion pipeline for 601,354 labelled query–product pairs. Downloads are pinned to a source commit and verified by SHA-256, and blocking data-quality checks stop the run on failure. *[manifest.json]*
- Designed leakage-controlled splits by normalised query text. The pipeline removed 168 training rows that duplicated test queries and reported 17 near-duplicates, without altering the test set. *[manifest.json]*
- Made every experiment reproducible from config files and seeds with locked dependencies; large data and model files are rebuilt by command, not stored in git. *[README.md]*

## Data Analyst

- Compared six relevance models on 181,701 human-labelled query–product pairs using query-grouped bootstrap confidence intervals; found frozen sentence embeddings underperformed a TF-IDF baseline (−0.012 macro F1). *[comparison_test_locked.md]*
- Quantified the decision cost of miscalibration: under fixed illustrative costs, the uncalibrated model's keep/exclude decisions cost 292.0 points per 1,000 pairs, worse than keeping every pair (189.2); calibration removed that loss. *[calibration/test_locked.md]*
- Showed in simulation that excluding search terms only because they look irrelevant performed no better than excluding nothing, while removing hundreds of valuable terms. *[simulation/policy_comparison.md]*

## Do not claim

Real advertising savings; deployment at a company; a public live demo (until the Hugging Face Space is actually running and you have opened it); multi-seed results; DistilBERT latency (not measured); that the demo examples show accuracy (they are hand-picked).
