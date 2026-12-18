# How SearchGuard decides: the maths, the thresholds, and where they came from

This page explains every number the decision rule uses, why it has that value, and when it was fixed. Its purpose is to make the choices defensible, not to make them look optimal: **none of the thresholds below was tuned on the locked test set, and none was tuned on simulator results.** The sensitivity analysis in `reports/simulation/` shows what happens when each one is changed.

## 1. Inputs

For one search term shown with one ad:

| Symbol | Meaning | Source |
|---|---|---|
| n | clicks so far | advertiser's ad report (demo: example numbers) |
| k | orders from those clicks | advertiser's ad report (demo: example numbers) |
| c | average cost per click | advertiser's ad report |
| p | product price | catalogue |
| m | contribution margin (share of price kept after costs) | advertiser |
| r₀ | advertiser's usual conversion rate | advertiser |
| P(E), P(S), P(C), P(I) | calibrated relevance probabilities for (search, product) | relevance model |

## 2. Is the term profitable? Break-even conversion rate

One click costs c. One sale earns p·m. The term pays for itself when its conversion rate CVR satisfies CVR · p · m ≥ c, so

**break-even CVR = c / (p · m)**

Example ("devil helmet", helmet ad): 1.50 / (249.95 × 0.35) = 1.71%, i.e. at least 1 sale in every 58 clicks. If c ≥ p·m the break-even rate is at least 100%: the term can never pay for itself, and the rule treats it as certainly unprofitable.

## 3. How sure are we? Beta-Binomial posterior

A raw ratio k/n is unreliable for small n (0 of 3 clicks says almost nothing). So the conversion rate is treated as uncertain:

- **Prior:** CVR ~ Beta(κ·r₀, κ·(1−r₀)), with κ = 50. This says "before seeing this term's data, expect the usual conversion rate, with the weight of 50 clicks of evidence".
- **Data:** k orders in n clicks, modelled as Binomial(n, CVR).
- **Posterior** (conjugate update): CVR | data ~ Beta(κ·r₀ + k, κ·(1−r₀) + n − k).
- **P(losing money)** = P(CVR < break-even | data), the Beta CDF at the break-even rate.

The posterior mean (κ·r₀ + k)/(κ + n) is shown on the demo as the "best estimate". With few clicks it stays near r₀; with many clicks it moves towards k/n. **P(losing money) is a model-based estimate, not a guarantee.** It depends on the prior and on the assumption that every click on the term has the same conversion rate.

## 4. The decision rule

```
if n < 5:                                   keep    (not enough evidence)
elif P(losing money) > 0.90:
    if P(E) + P(S) >= 0.5:                  review  (relevant but losing money: a person decides)
    else:                                   block   (exact-match negative for this search and this ad)
elif P(losing money) > 0.70:                review  (uncertain)
else:                                       keep
```

- **Relevance never blocks on its own.** It can only stop a block (protection). This follows the Phase 3 and Phase 4 findings: relevance-only exclusion did not beat keeping everything.
- **Protected does not mean profitable.** A protected term can be losing money; protection only means a human looks before it is blocked.
- **Block means a recommendation** to add the search as an *exact-match negative keyword* for that one ad. SearchGuard has no connection to Amazon Ads and executes nothing.

## 5. Why these thresholds

All were written into `configs/simulation_v1.yaml` before the first simulation run (commit `bbe1e4c`; protocol change log, 2026-12-16).

| Threshold | Value | Reasoning |
|---|---|---|
| Minimum clicks | 5 | A floor so that no term is blocked on a handful of clicks, even if the prior already leans unprofitable. The protocol planned a posterior-width rule; the fixed floor is simpler and is a stated deviation. |
| Block if P(losing money) > | 0.90 | Mistakes are asymmetric: keeping a bad term wastes its clicks, but blocking a good term loses all of its future sales and nobody notices. So blocking requires high confidence. |
| Review if P(losing money) > | 0.70 | Between "probably fine" and "confident enough to block" a person looks. 0.70 is a round, conventional choice; there was no data to tune it on without overfitting the simulator. |
| Protect if P(E) + P(S) ≥ | 0.5 | "More likely relevant than not". 0.5 is only meaningful because the probabilities are calibrated (ECE 0.026 for DistilBERT after temperature scaling). |
| Prior strength κ | 50 clicks | Weakly informative: one term's own data outweighs the prior after a few dozen clicks. |
| Review budget (simulation only) | 5% of terms | Reviews cost money ($2 each in the simulator) and time. |

## 6. Calibration choice

Temperature scaling (one parameter T, fitted by minimising log loss on the **calib** split) was declared the primary method before any calibration result existed. Vector scaling was the declared alternative and was rejected at the calib stage because it lowered macro F1 for every model. The test set was then used once to report the result. DistilBERT: T = 1.819, ECE 0.175 → 0.026, predictions unchanged (`reports/results_summary.md`).

## 7. Simulator policy vs single-search demo (documented differences)

The demo applies the same thresholds as the simulator's "Risk-aware + human review" policy, with two differences:

| | Simulator (Phase 4) | Demo `/decide` (one search at a time) |
|---|---|---|
| Prior mean | per-term: calibrated relevance × class conversion rates estimated from the whole batch of terms | the advertiser's usual conversion rate r₀ (one search gives no batch to estimate from) |
| Review budget | at most 5% of terms, highest spend first; candidates beyond the budget are **kept** | no budget: every review candidate is sent to review |

The first difference is supported by a Phase 4 finding: a pooled prior (one rate for every term) performed the same as the relevance-informed prior (difference within ±400 simulated dollars at every sensitivity setting). The second means the demo can recommend more reviews than the simulated policy would allow. `/decide_batch` applies the simulator's policy, including the budget.
