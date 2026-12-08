# Day 22 — Word2Vec (Skip-gram with Negative Sampling) from Scratch

Word embeddings: turn words into vectors so that words used in similar
contexts end up close together. Built with NumPy only — no gensim, no sklearn.

## The idea

One-hot word vectors know nothing about meaning: "king" and "queen" are as
far apart as "king" and "banana". Word2Vec fixes this by learning a dense
vector per word from the words around it. Skip-gram says: given a centre
word, predict its context words. Words that appear in similar contexts get
similar vectors, so cosine similarity becomes a measure of relatedness.

## The maths (brief)

- Two matrices: input embeddings `W_in` (vocab × 50) and output embeddings
  `W_out` (vocab × 50). The vector for a word is a row of `W_in`.
- For each (centre `c`, context `o`) pair, negative sampling turns the
  expensive softmax over the whole vocabulary into a cheap binary problem:

  `L = -log σ(u_o · v_c) - Σ log σ(-u_n · v_c)` over `k = 5` negatives `n`
  drawn from the unigram distribution raised to the 3/4 power.
- This is logistic regression per pair, so the gradient is the familiar
  `(σ(score) - label) · other_vector`, and both matrices are updated by SGD
  (learning rate 0.025, 200 epochs, window ±2).
- Similarity is cosine similarity between rows of `W_in`.

## Data

A hand-written corpus of ~80 sentences (616 tokens, 253 unique words) on six
mini-topics — royalty, family, animals, nature, jobs, food — so that real
neighbourhood structure can appear. Fixed seed (42), so the run is
reproducible: `python3 word2vec.py`.

## Results (measured, seed 42)

- Mean negative-sampling loss per pair: **4.1375 → 1.5721** over 200 epochs.
- Nearest neighbours (cosine similarity) — sensible, and the strongest pairs
  are the tightest co-occurrences:
  - `teacher` → students **0.826**, helped 0.725, lessons 0.638
  - `book` → girl **0.825**, read 0.772, story 0.715
  - `river` → deep **0.644**, bridge 0.614, water 0.591
  - `king` → stood 0.723, people 0.693, ceremony 0.632
  - `dog` → fish 0.637, bird 0.562
- Analogies (`a : b :: c : ?`) **failed on all four tests** — e.g.
  `man : king :: woman : ?` returned `hard, cried, museum` instead of
  `queen`. Doubling training to 400 epochs barely moved the loss (1.53) and
  did not fix them.
- Why: analogies need the *geometry* of many contrasting contexts, and 616
  tokens / 253 words is far too little data. Neighbours work because they
  only need direct co-occurrence; analogies need the whole vector space to
  line up. Real Word2Vec trains on billions of tokens — this is the honest
  small-data limit, and the reason the loss curve flattens while the
  analogies stay wrong.

## How to run

```bash
python3 word2vec.py   # ~40 s, prints neighbours + analogies, saves the plots
```

## Files

- `word2vec.py` — corpus, skip-gram trainer, evaluation, plots
- `loss_curve.svg` — mean loss per pair vs epoch
- `embeddings_pca.svg` — embeddings projected to 2-D with PCA (Day 4's method)

## What I learned

- Negative sampling is what makes Word2Vec practical: one sigmoid per
  positive pair plus five negatives, instead of a 253-way softmax.
- The `unigram^0.75` trick matters — it stops ultra-frequent words like
  "the" from dominating the negative samples.
- A first bug taught a real lesson: updating a weight row through a NumPy
  *view* of that row mid-pair corrupted the update and the loss diverged to
  NaN. Copying the vectors before the update fixed it.
- Embeddings are data-hungry: neighbours emerge from hundreds of tokens,
  but analogies need orders of magnitude more.
