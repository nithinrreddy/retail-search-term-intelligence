# SearchGuard: Retail Search-Term Relevance and Risk-Aware Ad Decisions

When you run shopping ads, your ad shows up for search terms you never chose. Some of them bring buyers; others burn money. The usual fix is to block bad terms as "negative keywords". Block the wrong one, though, and you lose sales you never knew you had.

SearchGuard asks a simple question: **can a model that understands what a shopper means help decide which search terms to block, without throwing away good traffic?**

It has two parts:

1. **Relevance.** Given a search query and a product, predict whether the product is an Exact match, a Substitute, a Complement or Irrelevant. Models are trained and tested on Amazon's [ESCI dataset](https://github.com/amazon-science/esci-data), which has real human labels.
2. **Decisions.** Combine that relevance with each term's own clicks and orders to recommend: keep it, block it, or send it to a person to review. This part is tested **only in a simulator**. It has never been used on a real ad account, and no real savings are claimed.

The project started as a small synthetic prototype. [Phase 0](docs/phase0_audit.md) audited that prototype honestly; its headline score did not reproduce, so everything was rebuilt from there.

## What I found

**1. Fine-tuned DistilBERT is clearly the best relevance model.** On the locked ESCI test set (181,701 query–product pairs, evaluated once per model):

| Model | Macro F1 [95% CI] | nDCG |
|---|---|---|
| Keyword overlap | 0.282 [0.278, 0.287] | 0.811 |
| BM25 | 0.310 [0.306, 0.315] | 0.818 |
| TF-IDF + logistic regression | 0.369 [0.363, 0.375] | 0.835 |
| Sentence embeddings (MiniLM) + LR | 0.357 [0.351, 0.362] | 0.810 |
| **DistilBERT cross-encoder** | **0.464 [0.457, 0.470]** | **0.847** |

It beats TF-IDF by +0.095 macro F1 [+0.088, +0.101], and the gain holds for products never seen in training. Surprisingly, off-the-shelf sentence embeddings did *worse* than plain TF-IDF.

**2. The best model was also the most overconfident, and that was fixable.** DistilBERT's calibration error was 0.175, the worst of any model. One number, temperature scaling (fitted on a separate split), brought it down to 0.026 without changing a single prediction. This matters because overconfident probabilities lead to bad block/keep decisions.

**3. Relevance alone is not a good reason to block a term.** In the simulator (200 random worlds × 3 scenarios), blocking terms just because they *look* irrelevant was no better than blocking nothing, and it removed hundreds of terms that were actually profitable.

**4. What works is reading the performance data carefully.** A Bayesian estimate of each term's conversion rate (how sure are we this term loses money?) beat the simpler policies on average in every scenario. Simulated gain over blocking nothing: +8,419 to +13,522 per world on average, versus +1,308 to +4,452 for the common "10 clicks, no orders" rule.

**5. Honest negative result: the relevance model added nothing measurable to the money.** A version of the Bayesian policy that ignores relevance scored the same. Where relevance *did* help was protection: with a human-review step for likely-relevant terms, wrongly blocked profitable terms fell from about 19–33 to 5–8 per world.

Every number above comes from a generated report. The full write-up, with all intervals, is in [`docs/evaluation_summary.md`](docs/evaluation_summary.md).

## What's built

- **Data pipeline:** download pinned to a source commit and checked with SHA-256, DuckDB + Parquet ingestion, data-quality checks, and splits that keep the same query out of both train and test.
- **Models:** keyword overlap, BM25, TF-IDF + LR, sentence embeddings, DistilBERT (trained on a free Colab T4), plus calibration.
- **Simulator and policies:** a seeded ad simulator, with checks that no policy can see the hidden answers.
- **Interactive demo:** open the app in a browser, type a search and a product, move the click and order sliders, and see keep / block / review with the reasons and numbers behind it. A switch at the top lets the viewer compare the DistilBERT and TF-IDF models on the same inputs. How to present it: [`docs/demo_script.md`](docs/demo_script.md).
- **API:** FastAPI with single, batch-CSV and decision endpoints, plus reason codes and model versions. Every endpoint takes a `model` choice (`distilbert` or `tfidf`); by default it uses DistilBERT on a CPU when the checkpoint folder is present, and otherwise TF-IDF (about 7 ms per product). The Docker image uses TF-IDF.
- **Monitoring:** drift checks (PSI), tested on four deliberate data shifts.
- **CI:** 59 tests. GitHub Actions runs 43 of them (the rest need the 1.1 GB dataset or PyTorch) and builds the Docker image.
- **Not built:** a dashboard. That's future work.

## Run it

Python 3.13. Everything except DistilBERT training runs on a laptop CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/base.txt && pip install -e . --no-deps

# Data (1.1 GB download; re-running skips finished steps)
python -m searchguard.esci.download
python -m searchguard.esci.ingest
python -m pytest -q
python audit/phase0_audit.py                      # re-checks the original prototype

# Relevance models (dev first; --final-eval touches the locked test set once)
python -m searchguard.run_baselines
python -m searchguard.run_baselines --final-eval
python -m searchguard.run_calibration --stage calib
python -m searchguard.run_calibration --final-eval

# Simulation
python -m searchguard.run_simulation

# API
pip install -r requirements/serving.txt
python -m searchguard.serving.export_model        # builds the model file (about 2 min)
uvicorn searchguard.serving.app:app --port 8000   # demo at http://localhost:8000, API docs at /docs
# or: docker build -t searchguard-api . && docker run -p 8000:8000 -v "$(pwd)/artifacts/serving:/app/artifacts/serving:ro" searchguard-api
```

DistilBERT and the sentence-embedding model are trained with `notebooks/phase2_colab.ipynb` on Google Colab (`requirements/neural.in`). `--final-eval` logs to `reports/esci/run_registry.jsonl` and refuses to run twice without a written reason, so the test set can't be quietly reused.

## Repository map

```
src/searchguard/   the project: esci/ (data), models/, evaluation/, calibration/, simulation/, serving/ (API), monitoring/
configs/           every setting and seed
reports/           every generated result (esci/, simulation/, serving/, monitoring/; phase0/ and v2/ for the prototype)
docs/              evaluation summary, model card, dataset card, experiment protocol, audit, resume bullets
tests/             pytest suite
notebooks/         Colab notebooks for GPU training
requirements/      base.txt (core), serving.txt (API), distilbert.in (serve DistilBERT), neural.in (GPU training)
src/*.py, data/    the original prototype, kept as a historical benchmark (modeling.py overwrites reports/ if run)
legacy/            the original requirements file, as received
```

## Limitations

- Development used 25% of the English training queries and a single training seed.
- The simulator's prices, costs and conversion rates are my assumptions, not real ad data. Results show how policies behave under those assumptions, not what anyone would save.
- The DistilBERT checkpoint (268 MB) is not in git; without it the API falls back to TF-IDF (dev macro F1 0.368), which makes obvious mistakes. Either model works best when all candidate products for a query are sent together. DistilBERT's CPU speed was not measured.
- ESCI's released test split combines the paper's public and private tests, so scores can't be compared with leaderboard numbers.
- More detail: [model card](docs/model_card.md), [dataset card](docs/dataset_card.md), and the [experiment protocol](docs/experiment_protocol.md), which logs every rule and every change made after seeing results.

## Credits

Data: Amazon Shopping Queries Dataset (Reddy et al., 2022, arXiv:2206.06588), Apache-2.0. Pretrained models: `distilbert/distilbert-base-uncased` and `sentence-transformers/all-MiniLM-L6-v2`, both Apache-2.0.
