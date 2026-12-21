# Day 34: Estimate Pi with Monte Carlo Simulation

## Idea
Monte Carlo means solving a problem by using random samples
many times. Here we estimate the value of pi (3.14159...)
just by throwing random points at a square and counting how
many land inside a circle.

## Maths in simple words
Take a square from -1 to 1 in both x and y. Its side is 2,
so its area is 4. Inside it, draw a circle with radius 1.
The circle area is pi x 1 x 1 = pi.

If points fall in the square fully at random, then:

inside points / total points = circle area / square area = pi / 4

So pi = 4 x inside / total.

A point (x, y) is inside the circle when x*x + y*y <= 1.

## Data
There is no dataset. The points are made by the code with
numpy random numbers. A fixed seed (42) is used, so the
result is the same every run.

## How to run
```
python3 monte_carlo_pi.py
python3 test_monte_carlo_pi.py
```
It prints the pi estimate for different numbers of points
and saves two pictures: `points.svg` (2000 random points,
inside and outside the circle) and `error_vs_points.svg`
(how the error changes with more points).

## Results (real measured numbers)
| points | inside | pi estimate | error |
|--------|--------|-------------|-------|
| 100 | 82 | 3.28000 | 0.13841 |
| 500 | 391 | 3.12800 | 0.01359 |
| 1000 | 800 | 3.20000 | 0.05841 |
| 5000 | 3920 | 3.13600 | 0.00559 |
| 10000 | 7893 | 3.15720 | 0.01561 |
| 50000 | 39301 | 3.14408 | 0.00249 |
| 100000 | 78524 | 3.14096 | 0.00063 |

Real pi is 3.14159. With only 100 points the estimate is
3.28, quite far. With 100000 points it is 3.14096, very
close. The error does not go down smoothly at every step:
1000 points gave a bigger error than 500 points, because
random points can be a little lucky or unlucky. But overall,
more points means a better answer. This is the law of large
numbers: averages get closer to the true value when the
sample is big.

## What I learned
- Monte Carlo uses randomness to estimate a number that is
  hard or slow to calculate directly.
- More samples give a better estimate, but slowly. To make
  the error about 10 times smaller, we need about 100 times
  more points.
- The same idea is used in real life for risk checking,
  price simulation in finance, and testing in games and AI.
