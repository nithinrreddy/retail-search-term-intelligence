# Model card

Two models matter in this project. The **DistilBERT cross-encoder** gives the best measured relevance, and the API and demo serve it on a CPU when its checkpoint folder is present. **TF-IDF + logistic regression** is the fallback: it needs only scikit-learn and a 3.6 MB file, and it is what the Docker image runs. All metrics are from `reports/esci/comparison_test_locked.md` (one locked-test evaluation each) and `reports/esci/calibration/test_locked.md`.

## Task

Given a shopper's search query and a product (title, brand, color, up to 500 characters of bullet points), predict the ESCI relevance class: **E**xact, **S**ubstitute, **C**omplement or **I**rrelevant. Output: four calibrated probabilities.

## Models

| | DistilBERT cross-encoder (served when present) | TF-IDF + LR (fallback, Docker) |
|---|---|---|
| Base | `distilbert/distilbert-base-uncased` (Apache-2.0), fine-tuned as a 4-class pair classifier | scikit-learn; features listed in `src/searchguard/models/tfidf_lr.py` |
| Training data | `train_fit`: 83,324 pairs, 4,176 queries (25% of the English small-version ESCI training queries) | same |
| Training | 3 epochs (pre-set), best epoch chosen on dev macro F1 (epoch 3), max length 128, batch 32, class-balanced loss, one seed; 1,015 s on a Colab Tesla T4 | C = 0.3 chosen on dev from a grid; class-balanced; 74 s on 2 CPU cores |
| Calibration | temperature scaling fitted on the calib split, T = 1.82 | temperature scaling fitted on the calib split, T = 1.20 |
| Size | 268.6 MB | 11.5 MB (3.6 MB compressed served file) |

## Performance, ESCI locked test (181,701 pairs, 8,956 queries)

| Metric | DistilBERT | TF-IDF + LR |
|---|---|---|
| Macro F1 [95% CI] | 0.464 [0.457, 0.470] | 0.369 [0.363, 0.375] |
| Accuracy | 0.518 | 0.443 |
| nDCG (E 1.0 / S 0.1 / C 0.01 / I 0) | 0.847 [0.844, 0.850] | 0.835 [0.832, 0.838] |
| F1 by class E / S / C / I | 0.585 / 0.516 / 0.334 / 0.421 | 0.540 / 0.420 / 0.142 / 0.374 |
| Macro F1, products unseen in training | 0.460 [0.454, 0.467] | 0.366 [0.360, 0.372] |
| ECE before → after temperature scaling | 0.175 → 0.026 | 0.034 → 0.032 (change −0.002 [−0.009, +0.004], not significant) |

Intervals are query-grouped bootstrap (2,000 resamples).

## Intended use

- Research and portfolio demonstration of relevance classification and calibration on a public dataset.
- Decision support for search-term review in a **simulated** advertising setting, where it was evaluated.

## Not intended for

- Automatically excluding search terms in a real advertising account. The decision rules have only been tested in a simulator, and relevance alone did not justify exclusions in any experiment.
- Ranking or filtering for languages other than English, or for product types far from the Amazon US catalogue.

## Limitations and risks

- Complement is hard: F1 0.334 (DistilBERT) and 0.142 (TF-IDF). Complement products are often misread as irrelevant, which matters because accessories can be valuable traffic.
- One training seed. Seed-to-seed variation is not measured.
- Trained on 25% of the training queries; scores on the full data may differ.
- The TF-IDF model scores a product partly against the other candidates sent for the same query; single-product requests score lower (dev macro F1 0.346 vs 0.368).
- DistilBERT's CPU latency in the API was not measured.
- Loading checks: the app refuses to start DistilBERT if a checkpoint file is missing, if the label order differs from E/S/C/I, or if the tokenizer does not lowercase text (the model is uncased); `/health` reports the SHA-256 prefix of the weights.
- Before calibration, DistilBERT's confidence was much higher than its accuracy. Use only the calibrated probabilities.
- The released test split combines the paper's public and private tests, so scores are not comparable with leaderboard numbers.
- DistilBERT was still improving at epoch 3 of a pre-set 3 epochs.
- The neural locked-test runs record `git_dirty: true`: the Colab notebook applied the `--predict-calib` update before it was on GitHub. The applied file is identical to the committed `src/searchguard/run_neural.py`.
- nDCG uses the paper's gains (E 1.0, S 0.1, C 0.01, I 0); the released ranking script swaps S and C, shown as a sensitivity column in the reports. Scores are computed in Python, not with trec_eval.

## Citation

Reddy, C. K., et al. (2022). *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search.* arXiv:2206.06588. Sanh, V., et al. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
