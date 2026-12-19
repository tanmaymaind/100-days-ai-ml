# Day 31: Ridge Regression from Scratch

## Idea
Normal linear regression can give strange weights when two features are
almost the same. Example: house size in square feet and house size in
square metres tell almost the same thing. The model may give a big
positive weight to one and a negative weight to the other. The
prediction can still look fine, but the weights are hard to trust.

Ridge regression fixes this by adding a small penalty on big weights.
The model then keeps weights smaller and more balanced.

## Maths in simple words
Normal regression only tries to make the error small:

    error = sum of (y - prediction)^2

Ridge adds one more part:

    total cost = error + lambda * (w1^2 + w2^2 + w3^2)

Lambda (written `lam` in code) controls the penalty. Lambda = 0 means
normal regression. A very big lambda pushes all weights near zero, and
then the model becomes too simple and error goes up.

The direct formula used in the code is:

    w = (X^T X + lambda * I)^-1 X^T y

## Data
Fake data with fixed seeds, so the result is the same every run.
Train data has 80 rows, test data has 400 rows.
x2 is almost the same as x1 (x2 = x1 + very small noise).
The true rule is y = 3*x1 + 0*x2 + 2*x3 + noise.

## How to run
```
python3 ridge_regression.py
```
It prints a table for different lambda values and saves
`ridge_lambda.svg`.

## Results (real measured numbers)
| lambda | w1 | w2 | w3 | train MSE | test MSE |
|--------|----|----|----|-----------|----------|
| 0 | 3.660 | -0.820 | 1.999 | 0.2491 | 0.3217 |
| 0.01 | 3.419 | -0.581 | 2.001 | 0.2492 | 0.3217 |
| 0.1 | 2.431 | 0.395 | 2.006 | 0.2522 | 0.3254 |
| 1 | 1.569 | 1.222 | 1.988 | 0.2592 | 0.3446 |
| 10 | 1.290 | 1.251 | 1.771 | 0.3579 | 0.5747 |
| 100 | 0.676 | 0.672 | 0.843 | 2.7365 | 4.1479 |
| 1000 | 0.119 | 0.119 | 0.135 | 7.2634 | 10.5948 |

With lambda = 0, w2 is -0.820 even though the true weight of x2 is 0.
That negative weight is the instability. With lambda = 1, the weight is
shared more evenly between x1 and x2 (1.569 and 1.222, total about 2.79,
close to the true 3). Test MSE is a little higher here (0.3446 vs
0.3217), so ridge is not magic on every dataset. Its main gain here is
stable, sensible weights. With lambda = 100 or 1000 the penalty is too
strong, weights shrink too much, and test MSE becomes very bad.

## What I learnt
Regularization means adding a penalty to keep the model simple.
Small lambda keeps the model almost the same. Medium lambda makes
weights stable. Very big lambda makes the model too weak.
So lambda must be chosen carefully, usually by checking on
validation data.
