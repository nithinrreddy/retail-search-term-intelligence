---
title: SearchGuard
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# SearchGuard demo

Should an advertiser keep paying for a shopper's search term, block it, or have a person check it?
Relevance models trained on Amazon's ESCI dataset (real human labels) plus a Bayesian estimate of
whether the search term loses money. The keep / block / review rules were evaluated only in a
simulator; clicks, orders and prices on this page are example numbers, and nothing here is
connected to a real ad account.

Source code, experiments and limitations: https://github.com/nithinrreddy/retail-search-term-intelligence
