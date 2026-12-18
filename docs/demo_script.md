# How to present the demo (about 3 minutes)

Before you begin: run `python -m searchguard.serving.check_demo`. It checks all 5 searches × 4 situations with both models and must end with "All scenarios behave as expected", then start the app (`uvicorn searchguard.serving.app:app --port 8000`) and open http://127.0.0.1:8000. Check the **Relevance model** switch at the top shows **DistilBERT** selected. The page opens on "devil helmet" → **Proven winner**.

## The setup (20 seconds)

> "When you run shopping ads, your ad shows for searches you never picked. Some bring buyers, some just burn money. Sellers block the bad ones as negative keywords, but block the wrong one and you lose sales. SearchGuard looks at two things, *does the product match the search* and *is the search making money*, and says keep, block, or have a person check."

> "This is a sports-gear store. Shoppers searched 'devil helmet'."

## Click through the four scenarios

**1. Proven winner** (green, keep)
> "My Bell helmet ad got 120 clicks and 6 sales. Each click costs $1.50 and each helmet sale earns about $87 profit, so it only needs 1 sale in every 58 clicks to pay for itself. It's getting 6 in 120, about 1 in 20. Keep it."

Point at the sentence under *Is this search worth paying for?*: it says exactly that.

**2. Too early to tell** (green, keep)
> "Same ad, but only 3 clicks. No orders yet, but three clicks prove nothing. The system refuses to block with fewer than 5 clicks. A lot of tools would panic here."

**3. Relevant but not selling** (amber, review)
> "200 clicks, no sales: it's very likely losing money. But look at the bottom: the model says this helmet *is* what the shopper wanted. Blocking a relevant search can cost sales later; maybe the price or the listing is the real problem. So it goes to a person instead of being blocked automatically."

This is the key idea. Say it slowly.

**4. Wasting money** (red, block)
> "Now my mouthguard ad is showing for 'devil helmet', because its title says 'Red Devil'. A keyword tool sees 'devil' and thinks it matches. The model reads the whole thing: a mouthguard is not a helmet. 90 clicks, no sales, and a $25 mouthguard earns so little that 1 in every 5 clicks would have to buy just to cover $1.50 a click. Block it, but only for this exact search and this ad."

This is the second key idea: *word match is not meaning*.

## Try another search (optional, 30 seconds)

The page has five real searches from Amazon's dataset: "devil helmet", "camo hat for toddler boy", "cacao beans", "the prose reader 11th edition" and "jeep hoodies for men". Pick one and click **Wasting money**. Each shows a different way an ad can be wrong:
- **camo hat for toddler boy**: a boys' cap, but plain black, not camo.
- **the prose reader 11th edition**: a book, but not the textbook.
- **jeep hoodies for men**: a men's top, but nothing to do with Jeep.

> "In every case the wrong product shares words or a category with the search. The model still catches that it isn't what the shopper meant."

## Compare the models (optional, 30 seconds)

On **Proven winner**, click **TF-IDF** in the switch at the top, then back to **DistilBERT**. Only the relevance model changes.
> "Both models get these products right, but look how sure they are. DistilBERT gives the helmet 83% exact-or-substitute; TF-IDF, which mostly counts matching words, gives 59%. Across Amazon's whole test set that's 0.464 vs 0.369 macro F1."

## Show it's live (optional, 20 seconds)

On **Relevant but not selling**, drag the **Orders** slider from 0 up to 3. At 1–2 orders it stays amber (not sure enough either way); at 3 it turns green. "It's reading the numbers, not following a script."

## The one-line summary

> "Behind this: I trained relevance models on Amazon's 600,000 human-labelled search–product pairs. Fine-tuned DistilBERT scored 0.464 macro F1 vs 0.369 for TF-IDF, and I calibrated its probabilities. Then I tested the decision rules in a simulator across 200 random worlds."

## Questions you may get

**"Why isn't it 100% sure?"**
The probabilities are calibrated: when it says 60%, it's right about 60% of the time. Raw DistilBERT was overconfident (calibration error 0.175); temperature scaling brought that down to 0.026. I'd rather show honest uncertainty.

**"Which model is this?"**
DistilBERT by default, fine-tuned on a free Colab GPU and running here on a laptop CPU. It was the most accurate of the six models I tested: 0.464 macro F1 on the locked ESCI test set, against 0.369 for TF-IDF + logistic regression and 0.310 for BM25. The switch at the top shows TF-IDF on the same inputs. (If DistilBERT isn't installed, its button is greyed out.)

**"Has this saved anyone money?"**
No, and I don't claim it has. The rules were tested in a simulator with stated assumptions. The honest finding: the Bayesian rules beat simple keyword blocking in every scenario, but the relevance model's main value was protecting good traffic (wrongly blocked profitable terms dropped from about 19–33 to 5–8 per world), not adding profit.

**"What if I type my own product?"**
Go ahead. It can still mislabel unusual or very short product names (macro F1 0.464 is far from perfect, and Complement is the hardest class). That's why relevance alone never blocks anything: blocking always needs the click and order evidence too.

**"Where do cost per click and price come from?"**
In real use, from the seller's ad report and product catalogue. In the demo they're typed in. Margin (35%) and usual conversion rate (3%) are the seller's own business numbers. The conversion rate is the starting guess before a search term has its own data.

**"Are these real products?"**
Yes. The titles come from Amazon's public ESCI dataset, and the dataset's own human labels agree with the model here: both helmets are Exact matches and the mouthguard is Irrelevant. The clicks, orders and prices are example numbers I typed in.

## Don't say

"Deployed", "used by a company", or "saves X dollars".
