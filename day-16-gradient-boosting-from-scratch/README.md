# Day 16 — Gradient Boosting Regressor from Scratch

Boosting with NumPy only — no scikit-learn.

## The idea

A random forest (Day 11) averages many *independent* trees. Gradient
boosting does the opposite: it grows trees **sequentially**, and each new
tree is trained to predict the **residual errors** of everything built so
far. The first tree gets the rough shape right; the second fixes its
biggest mistakes; the third fixes what's left — and so on. Each tree's
contribution is shrunk by a **learning rate**, so no single tree can
dominate. Many weak learners, added slowly, become one strong learner.

## The maths (brief)

For squared loss, `L = ½Σ(y − F(x))²`, the negative gradient at the
current prediction is just the residual:

```
−∂L/∂F = y − F(x)      (the residual)
```

So "gradient" boosting with squared loss is beautifully simple:

1. Start with `F₀(x) = mean(y)` — the best constant prediction.
2. At stage `m`, fit a shallow regression tree `hₘ` to the residuals
   `rᵢ = yᵢ − Fₘ₋₁(xᵢ)`.
3. Update: `Fₘ(x) = Fₘ₋₁(x) + lr · hₘ(x)`.

Each tree is a weak learner (depth 2 here — it can only make 4 step
levels). The split criterion inside each tree is the same as Day 8:
choose the split that minimises the weighted mean squared error of the
two children. The learning rate `lr` controls the trade-off: small `lr`
needs more trees but usually generalises better; `lr = 1` trusts every
tree fully and can overfit fast.

## The data

300 synthetic points (seed 42), `y = sin(2πx) + 0.3x + noise (σ=0.15)`,
split 80/20 train/test. A smooth non-linear curve a single shallow tree
can only approximate in steps — exactly the kind of shape boosting is
built to chase.

## How to run

```bash
python3 gradient_boosting.py
```

Outputs `fit.svg` and `learning_curve.svg`.

## Results (measured, seed 42)

| Model | Test MSE |
|-------|----------|
| Predict the mean (baseline) | 0.4409 |
| Single depth-2 tree | 0.0728 |
| Boosted, 100 trees, lr = 0.1 | **0.0278** (train 0.0166) |

Boosting cuts the single tree's error by ~62%, and the mean baseline's
by ~94%. The learning curve shows *how* it gets there:

| Trees | Test MSE |
|-------|----------|
| 1 | 0.3709 |
| 10 | 0.0964 |
| 50 | 0.0270 |
| 100 | 0.0278 |

The first few trees do almost all the work; after ~50 trees the test
error stops improving and even creeps up slightly (0.0270 → 0.0278) —
the model starts memorising noise. That flattening-then-rising tail is
the signal to stop adding trees.

**The learning-rate sweep** (100 trees each) tells the same story from
the other side:

| Learning rate | Test MSE |
|---------------|----------|
| 0.01 | 0.1003 |
| 0.05 | **0.0268** |
| 0.10 | 0.0278 |
| 0.30 | 0.0309 |
| 1.00 | 0.0378 |

Too small a rate (0.01) underfits — 100 trees aren't enough to reach the
curve. Too large (1.0) overfits — every tree is trusted too much. The
sweet spot here is a small rate with enough trees (0.05–0.1): the classic
boosting recipe of *slow learning, many weak steps*.

## What I learned

- Boosting and bagging (Day 11) attack opposite problems: bagging
  averages away variance, boosting chips away at bias, one residual at
  a time.
- With squared loss, "gradient" is just a fancy word for the residual —
  the maths collapses to "fit the errors of what you have so far".
- The learning rate and the number of trees are one knob, not two: a
  small rate needs more trees, and the pair has to be tuned together.
- Watch the test curve, not just the train curve: train MSE keeps
  falling (0.0166 at 100 trees) long after test MSE has stopped
  improving — that's overfitting, and the plot shows exactly where it
  starts.

![Boosted fit vs single tree](fit.svg)

![Boosting learning curve](learning_curve.svg)
