# Day 30: Apriori Association Rules from Scratch

## Idea
A shop wants to know which items people buy together. This is called
market basket analysis. Example: if many people buy bread and butter
together, the shop can keep them near each other or give a combo offer.

I made 300 fake shop baskets (fixed seed 42, so result is same every run).
Some patterns were put in on purpose: bread with butter, milk with cereal,
tea with sugar, and rice with dal. The job of the code is to find these
patterns back from the data, without being told.

## Maths in simple words
For a rule A -> B (A liya to B bhi liya):

- Support = baskets with both A and B / total baskets.
  It tells how common the pair is.
- Confidence = baskets with both A and B / baskets with A.
  It tells: A lene walo me se kitno ne B bhi liya.
- Lift = confidence / support of B.
  Lift = 1 means no real connection. Lift > 1 means A and B really
  come together more than chance.

Apriori trick: if a set is not frequent, any bigger set containing it
also cannot be frequent. So we first find frequent single items, then
pairs only from those items, then triples. This saves a lot of checking.
Here minimum support was 10% (at least 30 of 300 baskets) and minimum
confidence was 50%.

## How to run
```
python3 apriori.py
```
It prints frequent itemsets and rules, and saves `rules_lift.svg`.

## Results (real measured numbers)
- Total baskets: 300, items: 10
- Frequent itemsets: 8 single items, 24 pairs, 13 triples.
  Soap and shampoo were not frequent, so they dropped out at level 1.
- The planted patterns came back clearly:
  - bread -> butter: support 0.343, confidence 0.720, lift 1.91
  - cereal -> milk: support 0.323, confidence 0.915, lift 1.98
  - sugar -> tea: support 0.237, confidence 0.835, lift 2.14
  - dal -> rice: support 0.233, confidence 0.778, lift 2.10
- Some 3-item rules show even higher lift, for example
  dal + tea -> rice with lift 2.40, but their support is only 0.107.
  Small support means few baskets, so such rules need care before
  trusting them. High lift alone is not enough.

## What I learnt
Support, confidence and lift together tell the full story. A rule can
have high confidence just because B is common anyway; lift checks that.
Also, the Apriori pruning idea is simple but powerful: cut the search
early using frequent items only.
