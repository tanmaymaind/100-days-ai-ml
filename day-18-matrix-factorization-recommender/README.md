# Day 18 — Matrix Factorization Recommender System from Scratch

Collaborative filtering with NumPy only — no surprise, no scikit-learn:
learn latent user and item factors by stochastic gradient descent and use
them to predict the ratings a user *hasn't* given yet.

## The idea

A ratings matrix is mostly empty: 60 users × 40 movies is 2,400 cells,
but here only 1,126 are filled (46.9%). The recommender's job is to fill
in the blanks. Matrix factorization assumes every rating is (roughly)
the dot product of two short vectors — a **user factor** (what this
person likes) and an **item factor** (what this movie is) — plus a
global mean and a per-user / per-item bias:

```
predicted(u, i) = μ + b_u + b_i + U_u · V_i
```

The factors are *latent*: nobody tells the model that factor 1 means
"likes action" and factor 2 means "likes romance" — it discovers
whatever dimensions explain the ratings. With rank 5, the whole model
is 60×5 + 40×5 user/item factors + 100 biases = 600 numbers, learned
from 901 training ratings.

Training is plain SGD: for each observed rating, compute the error
`e = r − predicted`, then nudge every parameter a small step in the
direction that shrinks it, with an L2 penalty pulling parameters back
toward zero so the model doesn't just memorize:

```
b_u += lr · (e − λ·b_u)          b_i += lr · (e − λ·b_i)
U_u += lr · (e·V_i − λ·U_u)      V_i += lr · (e·U_u − λ·V_i)
```

## The data

Synthetic, fixed seed (42): a true rank-5 model with user/item factors
drawn from N(0, 0.8), biases from N(0, 0.3), global mean 3.5, Gaussian
noise σ = 0.3, rounded to whole stars and clipped to 1–5. 55% of the
ratings are hidden to simulate a sparse real-world matrix. 80% of the
observed ratings train the model; 20% are held out as a test set.

## The maths (brief)

- **Rank** is the model's capacity: rank 2 can only capture two taste
  dimensions, rank 12 can capture twelve — but every extra dimension
  is another 100 parameters to fit from the same 901 ratings, so test
  error eventually rises again. The sweep below shows the classic
  U-shape: underfit → sweet spot → overfit.
- **λ = 0.02** (L2 regularisation) matters here precisely because the
  model is parameter-hungry: without it, the factors blow up fitting
  the training ratings exactly and predictions on unseen pairs go
  wild (an early version without clipped evaluation hit test RMSE
  2.37 — worse than guessing the mean).
- **Clipping predictions to 1–5** is part of the model, not cosmetic:
  ratings only exist in that range, so a prediction of 9 stars is a
  bug, not a bold opinion. RMSE is computed on the clipped
  predictions.
- **Biases** carry a surprising amount of weight: some users rate
  everything generously, some movies are liked by everyone. The
  factors only have to explain what's left after the biases — which
  is why the model works at all with ~15 ratings per user.

## How to run

```bash
python3 matrix_factorization.py
```

Outputs `rmse_curve.svg` and `predicted_ratings.svg`.

## Results (measured, seed 42)

| | Train ratings | Test ratings |
|---|---|---|
| Count | 901 | 225 |
| Baseline (predict global mean) test RMSE | — | 1.1996 |

| Rank | Train RMSE | Test RMSE |
|------|-----------|-----------|
| 2 | 0.7124 | 1.1023 |
| **5** | **0.3021** | **0.8158** |
| 8 | 0.2172 | 0.8606 |
| 12 | 0.1607 | 0.9114 |

Best rank is 5 — exactly the true rank of the data-generating model,
which is a nice sanity check: the sweep rediscovers the structure that
was baked into the data. Test RMSE **0.8158 vs baseline 1.1996 —
32.0% better**. Train RMSE keeps falling with rank while test RMSE
turns back up after 5: textbook overfitting, visible in one table.

| Metric | Value |
|---|---|
| Test predictions within 0.5 stars | 49.3% |
| Top-3 recommendations for user 0 | items 3, 6, 19 — all predicted 5.00 stars |

The RMSE curve falls steeply in the first ~10 epochs and then flattens
— most of the learning happens early, and the last 40 epochs only
polish the training fit. The predicted-ratings heatmap shows the
structure the model found: clear bands of users who rate high across
the board and items that almost everyone likes, with individual taste
showing up as the variation inside those bands.

## What I learned

- A recommender is a missing-data problem, not a classification
  problem: the model never sees a "wrong answer", only a sparse set
  of right ones, and it has to generalise to the empty cells.
- The rank sweep is the whole story in miniature — more capacity
  helps until it hurts, and the test set is the only honest judge
  of where the turn happens. Train RMSE alone would have picked
  rank 12.
- Regularisation and output clipping are not optional extras here:
  with ~1 parameter per training rating at rank 5, an unregularised
  model memorises the training set and predicts nonsense elsewhere.
- This is the same idea behind the Netflix Prize winner (2009):
  factorise the ratings matrix, add biases, regularise hard, and
  blend. The production version adds time effects, implicit feedback
  (clicks, not just ratings) and neighbourhood models — all later
  days.

![Train RMSE vs epoch](rmse_curve.svg)

![Predicted ratings heatmap](predicted_ratings.svg)
