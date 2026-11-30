# Day 14 — Support Vector Machine (SVM) from Scratch

A linear SVM trained with subgradient descent on the hinge loss — no
scikit-learn, just NumPy. The data is two overlapping 2-D Gaussian blobs
(seed 42, 200 points, 80/20 train/test split).

## The idea

An SVM finds the hyperplane that separates two classes with the **largest
margin**. The points closest to the boundary — the **support vectors** —
decide where the boundary sits; every other point could move and the answer
would not change. That is why an SVM is memory-efficient: after training,
only the support vectors matter.

## The maths (brief)

Decision function: `f(x) = w · x + b`, predict +1 if `f(x) >= 0`, else -1.

We minimise the regularised hinge loss:

```
L(w, b) = (1/2) * ||w||²  +  C * Σ max(0, 1 − yᵢ (w · xᵢ + b))
```

- The first term pushes the margin `2 / ||w||` as wide as possible.
- The hinge term penalises points on the wrong side of the margin.
- `C` trades the two off: small C = wide margin, tolerates mistakes;
  large C = fits the data tightly, margin shrinks.

Subgradient of the hinge part for one point:

- `0` if `yᵢ (w · xᵢ + b) >= 1` (correct and outside the margin)
- `−yᵢ xᵢ` (for w), `−yᵢ` (for b) otherwise

Averaged over the training set, stepped downhill for 2000 epochs at
learning rate 0.01.

## How to run

```bash
python3 svm.py
```

## Results (measured)

Main model (`C = 1.0`):

| Metric | Value |
|---|---|
| Learned weights | `w = [0.3535, 0.3651]`, `b = 0.1049` |
| Margin width `2 / \|\|w\|\|` | **3.9355** |
| Support vectors | **72 / 160** training points |
| Train accuracy | **95.00%** |
| Test accuracy | **87.50%** |

The C sweep shows the classic trade-off — accuracy on the test set is flat
(87.5%) for small C and rises to 90% once C ≥ 5, while the margin collapses
from 93.0 down to 1.8:

| C | Train acc. | Test acc. | Margin width |
|---|---:|---:|---:|
| 0.01 | 94.37% | 87.50% | 93.05 |
| 0.1 | 94.37% | 87.50% | 9.81 |
| 0.5 | 96.25% | 87.50% | 4.76 |
| 1.0 | 95.00% | 87.50% | 3.94 |
| 5.0 | 96.25% | 90.00% | 2.68 |
| 10.0 | 96.25% | 90.00% | 2.24 |
| 50.0 | 96.88% | 90.00% | 1.80 |

## Plots

![Decision boundary with margin and support vectors](decision_boundary.svg)

![Accuracy and margin vs C](accuracy_vs_c.svg)

## What I learned

- The margin is the whole point of an SVM: maximising it is a form of
  regularisation, which is why SVMs generalise well on small datasets.
- `C` is not a "more is better" knob — past a point it only shrinks the
  margin for no extra test accuracy (here 90% from C = 5 onward).
- The support vectors are a large share of the data (72/160) because the
  blobs overlap — with cleanly separated data that number would be tiny.
- Subgradient descent works, but it is slow to converge compared to the
  dual/QP solvers real libraries use — fine for learning, not for production.
