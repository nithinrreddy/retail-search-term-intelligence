# How the demo examples were chosen (and where the model fails)

The demo page shows six searches. They are **illustrations, chosen because they explain the idea clearly**. They are not evidence of accuracy. Accuracy is measured once, on the locked test set: DistilBERT macro F1 0.464, which means the model is wrong on roughly half of the pairs (`reports/results_summary.md`).

## What is real and what is not

| Part of the demo | Real? |
|---|---|
| Search text and product titles | Real, from Amazon's ESCI dataset (dev and calib splits, never the locked test set) |
| "Human label" shown for each product | Real ESCI label (a single human judgement, which can itself be wrong) |
| Model labels and probabilities | Real outputs of the trained models |
| Clicks, orders, prices, cost per click, margin, usual conversion rate | Made-up example numbers, chosen so that each situation shows a different rule |
| Keep / review / block | Output of the decision rule (`docs/decision_policy.md`), evaluated only in the simulator |

## Screening procedure

1. **Candidate sets (dev + calib splits only).** For each query, a set was formed from one product the humans labelled Exact (the "ad"), one labelled Irrelevant (the "wrong ad") and two more products from the same query, with titles of 15–90 characters so they fit on screen.
2. **TF-IDF filter.** A set was kept only if the TF-IDF model labelled the ad Exact with P(E)+P(S) ≥ 0.5 and the wrong ad Irrelevant with P(E)+P(S) < 0.5. This produced **91 candidate sets**. TF-IDF therefore passes all 91 by construction; this is a selection step, not a result.
3. **DistilBERT check.** The same rule was applied to DistilBERT on the author's laptop (the run also confirmed that the laptop reproduces the Colab predictions: largest probability difference 0.001, same label on 300 of 300 pairs). **30 of the 91 sets passed for both models.**
4. **Hand selection.** From the 30, five were picked by judgement: short, everyday product types, and each showing a different kind of mistake (same word, wrong product; right category, wrong attribute; wrong format; wrong book; wrong theme). Skipped: sets about weapons or gift cards, sets where either model mislabelled one of the two extra products, and sets where the gap between the ad and the wrong ad was small (for example "girls high heels size 1", gap 0.11 in P(E)+P(S)). The five chosen sets have all eight labels right (four products × two models).

So the five main searches are a **favourable, hand-picked subset** (30 of 91 candidates, which were themselves pre-filtered by TF-IDF). They show how the system behaves when the model is right.

## A genuine failure: "red onions fresh"

The demo includes this search, marked as a model error, because it shows how the system behaves when the model is wrong.

| Product | Human label | TF-IDF | DistilBERT |
|---|---|---|---|
| Onion Red Bag Organic, 48 Ounce (the ad) | Exact | Exact (E+S 0.60) | **Irrelevant** (E 0.33, S 0.21, C 0.03, I 0.43) |
| Onion Red Organic | Exact | Exact | **Irrelevant** (same probabilities) |
| Onions Bunch Organic Red, 1 Count | Exact | Exact | Exact (E 0.60) |
| Mrs. Cubbison's French Bread Croutons | Irrelevant | Irrelevant | Irrelevant (I 0.63) |

The model that is better on average (DistilBERT) is wrong on two of the four products here, and TF-IDF is right. One plausible reading, not verified: the products DistilBERT rejects say "onion" while the query says "onions", and the one it accepts says "onions". The decision still comes out right ("person checks" for the relevant-but-unprofitable case) only because P(E)+P(S) = 0.54 is just above the 0.5 protection line. A slightly different probability would have allowed an automatic block of a relevant product. This is why relevance alone never blocks, and why blocking also requires strong financial evidence.

ESCI's own labels are noisy too: the same query lists "Lundberg Family Farms Thin Stackers Brown Rice ... Grain Cakes" as an *Exact* match for "red onions fresh".

## The 40 (now 48) scenario checks are regression tests

`python -m searchguard.serving.check_demo` runs every search × situation through every installed model (6 × 4 × 2 = 48 checks) and confirms the decision matches the story on the page. It exists so that a code, model or threshold change cannot silently break the demo. It does **not** measure accuracy: the scenarios were chosen to pass.
