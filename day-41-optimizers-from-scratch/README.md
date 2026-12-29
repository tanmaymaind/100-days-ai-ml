# Day 41: Gradient Descent vs Momentum vs Adam

## Idea

When we train a model, an optimizer slowly changes the weights to make the
loss smaller. In this project I compared three optimizers from scratch:

1. Gradient Descent
2. Momentum
3. Adam

I used a simple bowl shaped loss:

```
loss = x^2 + 10 * y^2
```

The best point is (0, 0), where the loss is 0. The y direction is much
steeper than the x direction, so plain gradient descent has to use a small
learning rate, and then it moves very slowly in the x direction.

## Maths in short

Gradient of the loss:

```
gradient = [2x, 20y]
```

Gradient descent update:

```
point = point - learning_rate * gradient
```

Momentum also keeps a velocity, so past steps keep helping:

```
velocity = 0.9 * velocity - learning_rate * gradient
point = point + velocity
```

Adam keeps two running averages, one of the gradient (m) and one of the
squared gradient (v). It divides by the square root of v, so every
coordinate gets its own step size. Steep directions get smaller steps and
flat directions get bigger steps.

## How to run

```
python3 optimizers.py
```

It prints the results and saves `loss_curve.svg`.

## Results (real output)

Start point (5, 1), start loss 35.0. Total 300 steps.

| Optimizer | Learning rate | Loss after 10 steps | Loss after 50 steps | Steps to loss < 0.01 |
|---|---|---|---|---|
| Gradient Descent | 0.01 | 16.805491 | 3.315489 | 194 |
| Momentum | 0.01 | 2.358257 | 0.145971 | 37 |
| Adam | 0.2 | 10.87129 | 0.177116 | 31 |

## What I learned

- With the same learning rate (0.01), momentum reached loss < 0.01 in
  37 steps, but plain gradient descent took 194 steps. Momentum is about
  5 times faster here.
- Adam reached it in 31 steps. It can use a bigger learning rate because
  it adjusts the step size for each coordinate separately.
- Momentum and Adam both overshoot a little near the bottom, so their loss
  goes up and down for some steps before settling. That is why momentum's
  loss at step 50 (0.146) is higher than the 0.01 it had already crossed
  at step 37.
- After 300 steps all three are almost at (0, 0). Gradient descent's final
  loss was 0.00013601, still the highest of the three.
