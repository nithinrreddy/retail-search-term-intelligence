# SearchGuard: Retail Search-Term Relevance and Risk-Aware Ad Decisions

[![CI](https://github.com/nithinrreddy/retail-search-term-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/nithinrreddy/retail-search-term-intelligence/actions/workflows/ci.yml)

When you run shopping ads, your ad shows for searches you never chose. Some bring buyers, others burn money. Advertisers block the bad ones as negative keywords; block the wrong one and you lose sales you never knew you had.

**SearchGuard asks: can a model that understands what a shopper means, combined with careful statistics on clicks and orders, decide which search terms to block without throwing away good traffic?**

![Demo: switching scenarios and dragging the orders slider](docs/images/demo.gif)

| What | Status |
|---|---|
| Relevance models trained and tested on Amazon's ESCI dataset | **Real data**, human labels, locked test set evaluated once per model |
| Keep / review / block decision rules | **Simulated only**: 200 random worlds × 3 scenarios; dollar figures are not real savings |
| Interactive demo and Experiments & Results page | Runs locally or in Docker; Hugging Face Space prepared, not yet deployed |

## Architecture

```mermaid
flowchart LR
  A["ESCI dataset<br/>real searches, products,<br/>human labels"] --> B["Ingestion<br/>DuckDB + Parquet,<br/>query-disjoint splits"]
  B --> C["Relevance models<br/>TF-IDF + LR, DistilBERT"]
  C --> D["Temperature scaling<br/>fitted on calib split"]
  D --> E["Calibrated<br/>P(Exact, Substitute,<br/>Complement, Irrelevant)"]
  F["Search-term history<br/>clicks, orders,<br/>cost per click, price"] --> G["Bayesian break-even test<br/>Beta-Binomial<br/>P(losing money)"]
  E --> H{"Decision rule"}
  G --> H
  H --> I["keep / review /<br/>block recommendation"]
  C -.-> T["Locked test set<br/>evaluated once"]
  S["Simulator<br/>200 worlds x 3 scenarios"] --> P["Policy comparison<br/>vs 3 baseline families"]
  H --> P
  I --> W["FastAPI app<br/>demo, /experiments,<br/>/decide, batch CSV"]
```

## Results

### Part A: relevance on real data (ESCI locked test set, 181,701 pairs)

| Model | Macro F1 [95% CI] | nDCG | ECE before → after calibration |
|---|---|---|---|
| Keyword overlap | 0.282 [0.278, 0.287] | 0.811 | 0.055 |
| BM25 | 0.310 [0.306, 0.315] | 0.818 | 0.082 |
| Sentence embeddings (MiniLM) + LR | 0.357 [0.351, 0.362] | 0.810 | 0.144 → 0.036 |
| TF-IDF + logistic regression | 0.369 [0.363, 0.375] | 0.835 | 0.034 → 0.032 |
| **DistilBERT cross-encoder (fine-tuned)** | **0.464 [0.457, 0.470]** | **0.847** | **0.175 → 0.026** |

- DistilBERT beats TF-IDF by **+0.095 macro F1 [+0.088, +0.101]** (paired query-grouped bootstrap). It is still wrong on about half of the pairs, and Complement is the hardest class (F1 0.334).
- The most accurate model was the most overconfident. **Temperature scaling** (one parameter, fitted on a separate split) cut its calibration error from 0.175 to 0.026 without changing any prediction.
- Off-the-shelf sentence embeddings did worse than plain TF-IDF.

Per-class precision/recall/F1, confusion matrices and Brier scores: [`reports/results_summary.md`](reports/results_summary.md).

### Part B: decision policies (simulated, aligned scenario)

![Simulated profit versus never blocking](docs/images/policies.png)

| Policy family | Profit vs never blocking [middle 95% of worlds] | Profitable sales missed | Blocks |
|---|---|---|---|
| Relevance only (calibrated model) | −$369 [−$2,161, +$1,033] | 144 | 982 |
| Financial only ("10 clicks, 0 orders") | +$1,308 [−$150, +$2,991] | 217 | 729 |
| Financial only (Bayesian) | +$8,540 [+$5,472, +$12,003] | 34 | 539 |
| **SearchGuard (combined + human review)** | **+$8,824 [+$5,767, +$12,465]** | **8** | **117** (+530 reviews) |

What this shows, including what did not work:
- **Relevance alone does not pay.** Blocking terms that merely look irrelevant is no better than never blocking.
- **Careful statistics do.** The Bayesian break-even test beats the common "10 clicks, no orders" rule in all three scenarios.
- **Negative finding:** giving the Bayesian test the relevance model's output adds no measurable profit (−$120 [−$1,138, +$603]).
- **Where relevance helps is protection.** Sending likely-relevant losing terms to a person cuts profitable sales lost from 34 to 8 per world. The simulated reviewer is assumed never to make mistakes, so this is a best case.
- **Threshold sensitivity:** changing any one threshold trades profit against wrongly blocked profitable terms, and no setting changes the ranking against the baselines.

All metrics, all scenarios, intervals and the sensitivity grid: [`reports/simulation/policy_comparison.md`](reports/simulation/policy_comparison.md), also shown on the app's **Experiments & Results** page:

![Experiments and results page](docs/images/experiments.png)

## How a decision is made

For one search term: the **break-even conversion rate** is cost per click ÷ (price × margin). A **Beta-Binomial posterior** combines the advertiser's usual conversion rate (worth 50 clicks) with the term's own clicks and orders, and gives P(losing money) = P(conversion rate < break-even). Then:

- **Fewer than 5 clicks:** keep.
- **P(losing money) > 90%:** block, but send it to review if the product is likely relevant (P(Exact) + P(Substitute) ≥ 50%).
- **70–90%:** review.
- **Otherwise:** keep.

Relevance never blocks on its own, and a block is a recommendation (an exact-match negative keyword for one ad); nothing is sent to Amazon Ads. The thresholds were fixed before the first simulation run. Full derivation, the reasoning behind each threshold, and how the single-search demo differs from the simulated policy: [`docs/decision_policy.md`](docs/decision_policy.md).

## Interactive demo

![Demo page](docs/images/demo.png)

Six real ESCI searches with four situations each, a switch between DistilBERT and TF-IDF, the human label next to every prediction, and an expandable panel that shows the maths with live numbers. One search (**"red onions fresh"**) is a genuine DistilBERT error, shown on purpose. Screenshots above were taken on a machine without the DistilBERT checkpoint, so they show TF-IDF.

How the examples were chosen (30 of 91 screened sets passed for both models; 5 hand-picked) and why the 48 scenario checks are regression tests, not accuracy measurements: [`docs/demo_examples.md`](docs/demo_examples.md). Talk track for presenting: [`docs/demo_script.md`](docs/demo_script.md).

## Run it

Python 3.11+. Everything except DistilBERT training runs on a laptop CPU.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements/base.txt -r requirements/serving.txt && pip install -e . --no-deps
python -m pytest -q

# demo (needs model files in artifacts/serving/, see docs/deployment.md)
python -m searchguard.serving.check_demo                # regression check of the demo scenarios
uvicorn searchguard.serving.app:app --port 8000         # demo: http://127.0.0.1:8000, results: /experiments, API: /docs
```

Full reproduction from raw data:

```bash
python -m searchguard.esci.download && python -m searchguard.esci.ingest    # 1.1 GB, pinned commit, SHA-256 checked
python -m searchguard.run_baselines                       # dev split only
python -m searchguard.run_baselines --final-eval          # locked test set, once (logged in run_registry.jsonl)
# DistilBERT + sentence embeddings: notebooks/phase2_colab.ipynb on a free Colab T4
python -m searchguard.run_calibration --stage calib && python -m searchguard.run_calibration --final-eval
python -m searchguard.run_simulation                      # about 5 minutes on 2 CPU cores
python -m searchguard.report_results                      # readable summary of the real-data results
python -m searchguard.serving.export_model                # rebuilds the TF-IDF model file for the app
```

Docker and free hosting on Hugging Face Spaces: [`docs/deployment.md`](docs/deployment.md).

## Engineering

- **Tests:** 78 tests (unit tests for metrics, splits, calibration, simulator scoring and policies; integration tests for every API endpoint, including invalid inputs). GitHub Actions runs 59 of them on every push (the rest need the 1.1 GB dataset or PyTorch) and builds the Docker image.
- **Leakage controls:** splits by normalised query text; test-matching training queries removed; policies can only see observed columns (a test enforces it); simulated outcomes scored on weeks the policies never saw.
- **Test-set discipline:** `--final-eval` refuses to run twice without a written reason and logs every run with its git commit.
- **Reproducibility:** seeds and every setting in `configs/`, locked dependencies in `requirements/`, and a protocol change log recording every change made after results were seen ([`docs/experiment_protocol.md`](docs/experiment_protocol.md)).

## Limitations

- Development used 25% of the English training queries and a single training seed; seed-to-seed variation is not measured.
- The simulator's prices, costs and conversion rates are assumptions, not real ad data, and the simulated reviewer is perfect. Results show how policies compare under those assumptions, not what anyone would save.
- The demo examples are a favourable, hand-picked subset; accuracy is measured only on the locked test set.
- The DistilBERT checkpoint (268 MB) is not in git. Without it the app uses TF-IDF, which makes obvious mistakes. DistilBERT's CPU latency was not measured.
- ESCI's released test split combines the paper's public and private tests, so scores are not comparable with leaderboard numbers.

## Documents

[Evaluation summary](docs/evaluation_summary.md) · [Model card](docs/model_card.md) · [Dataset card](docs/dataset_card.md) · [Decision policy](docs/decision_policy.md) · [Demo examples](docs/demo_examples.md) · [Experiment protocol](docs/experiment_protocol.md) · [Phase 0 audit of the original prototype](docs/phase0_audit.md) · [Deployment](docs/deployment.md) · [Interview guide](docs/interview_guide.md) · [Résumé bullets](docs/resume_bullets.md)

```
src/searchguard/   esci/ (data), models/, evaluation/, calibration/, simulation/, serving/ (app), monitoring/
configs/           every setting and seed
reports/           generated results (esci/, simulation/, serving/, monitoring/, results_summary.md)
docs/              the documents above, plus images/
deploy/            Hugging Face Space files
requirements/      base.txt, serving.txt, distilbert.in, neural.in
src/*.py, data/    the original prototype, kept as a historical benchmark
```

## Credits

Data: Amazon Shopping Queries Dataset (Reddy et al., 2022, arXiv:2206.06588), Apache-2.0. Pretrained models: `distilbert/distilbert-base-uncased` and `sentence-transformers/all-MiniLM-L6-v2`, both Apache-2.0.
