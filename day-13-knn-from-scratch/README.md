# Day 13 — K-Nearest Neighbours (KNN) from Scratch

The laziest classifier there is: it does no training at all. It just
memorises the training set, and at prediction time it looks at the `k`
closest training points and takes a majority vote. No weights, no
gradient descent, no loss function — the whole "model" is the data
itself. That makes it a great way to see the bias–variance trade-off
with your own eyes: small `k` is twitchy, large `k` is smooth.

## The idea

To classify a new point:

1. Compute its Euclidean distance to **every** training point.
2. Take the `k` nearest ones.
3. Predict the majority class among them.

Odd `k` avoids ties in a two-class problem (with even `k` a 2–2 split
needs a tie-break rule — here `np.argmax` on the vote counts would
favour class 0, which is arbitrary, so I only report odd `k` as the
best and scan `k = 1 … 15` to show the shape).

## The maths — in brief

Euclidean distance between a test point `x` and a training point `x'`:

```
d(x, x') = sqrt( Σ (x_j − x'_j)² )
```

Prediction:

```
ŷ = argmax_c  Σ  1[y_i = c]     over the k nearest x_i
```

KNN is a **non-parametric, lazy** learner: it makes no assumption
about the shape of the decision boundary, and all the work happens at
prediction time. That is also its weakness — predicting one point
costs a full scan of the training set, O(n · d), and in high
dimensions every point is roughly equally far from every other point
(the curse of dimensionality), so distance stops meaning much.

## The data

Two 2-D Gaussian blobs with overlapping tails, generated with a fixed
seed (`numpy` `default_rng(42)`), so the run is reproducible:

| Class | Mean | Std | Points |
|---|---|---:|---:|
| 0 | (0.0, 0.0) | 1.2 | 200 |
| 1 | (2.5, 2.0) | 1.2 | 200 |

Shuffled with the same seed, then split 300 train / 100 test.
Train: 151 of class 0, 149 of class 1. Test: 49 of class 0, 51 of
class 1. The blobs overlap, so no classifier can score 100% — the
Bayes error is baked in.

## How to run

```bash
python3 knn.py
```

Requires NumPy and matplotlib only. Prints the accuracy for every
`k = 1 … 15`, the best `k`, and its confusion matrix; saves
`accuracy_vs_k.svg` and `decision_boundary.svg`.

## Measured results

Accuracy vs `k` on the 100-point test set:

| k | Accuracy |
|---:|---:|
| 1 | 0.85 |
| 2 | 0.91 |
| **3** | **0.94** |
| 4 | 0.92 |
| 5 | 0.92 |
| 6 | 0.92 |
| 7 | 0.92 |
| 8 | 0.92 |
| 9 | 0.92 |
| 10 | 0.93 |
| 11 | 0.92 |
| 12 | 0.92 |
| 13 | 0.92 |
| 14 | 0.92 |
| 15 | 0.92 |

**Best k = 3, test accuracy 0.94.** Confusion matrix at k = 3
(rows = actual, columns = predicted):

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| **Actual 0** | TN = 46 | FP = 3 |
| **Actual 1** | FN = 3 | TP = 48 |

6 test errors out of 100 — all of them sitting in the overlap region
between the blobs, circled in red on the decision-boundary plot.

## What I learned

- **k = 1 is the noisiest choice.** A single nearest neighbour means
  one stray training point flips the prediction — here it scored
  0.85, the worst of all. This is high variance: the boundary
  follows every bump in the training data.
- **Accuracy saturates fast.** After k = 3 the curve flattens at
  0.92–0.93 and barely moves — the remaining errors are points in
  the overlap zone where the two classes genuinely mix, and no
  amount of smoothing can separate them. That flat 0.92 plateau is
  the data's noise floor, not a failure of the model.
- **Odd k matters in practice.** With even k a vote can tie; an
  arbitrary tie-break silently biases the classifier. Using odd k
  for binary problems is a free fix.
- **Lazy is expensive at prediction time.** The decision-boundary
  plot needed a 200×200 grid = 40,000 predictions, each scanning all
  300 training points — that is why real KNN uses KD-trees or
  ball trees instead of brute force. Training was instant; the grid
  was the slow part.
- **Feature scaling is a hidden assumption.** Euclidean distance
  treats both axes equally. If one feature were measured in metres
  and the other in millimetres, the millimetre axis would dominate
  every distance — standardising features first is not optional in
  real KNN work.
