# Day 19 — Bayesian A/B Testing from Scratch (Beta-Binomial)

**Topic:** Statistics / probability — Bayesian inference, conjugate priors,
Monte-Carlo posterior sampling, expected loss.

## The idea

Day 6's frequentist A/B test answers *"is the difference significant?"*.
A Bayesian A/B test answers the question a product team actually asks:
*"what is the probability that variant B is better than A — and by how much?"*

Each visitor converts with some unknown probability `p`. With `n` visitors
and `k` conversions the likelihood is Binomial(n, p). Put a Beta(a, b) prior
on `p` and the posterior is again Beta — the Beta distribution is the
**conjugate prior** for the Binomial, so no MCMC is needed:

```
prior:      p ~ Beta(a, b)
likelihood: k ~ Binomial(n, p)
posterior:  p | data ~ Beta(a + k, b + n - k)
```

With a flat prior Beta(1, 1) (uniform on [0, 1]) the posterior is
Beta(1 + k, 1 + n − k). We then draw 200,000 Monte-Carlo samples from the
two posteriors and read off everything we care about:

- **P(B > A)** — the probability variant B beats control A
- **Expected uplift** — E[(p_B − p_A) / p_A]
- **95% credible intervals** — "there is a 95% probability the true rate
  lies in this range" (unlike a frequentist confidence interval, this
  statement is literally true)
- **Expected loss** — how much conversion rate you expect to give up if
  you pick the wrong arm. Ship rule used here: ship B when P(B > A) > 0.95.

## The data

Synthetic, fixed seed (`rng = 19`): control converts at 10%, variant at
12%, 1,000 visitors each — a realistic small effect.

## How to run

```bash
python3 bayesian_ab_test.py
```

NumPy + matplotlib only. Outputs `posterior.svg` and `uplift.svg`.

## Measured results

| | Control A | Variant B |
|---|---|---|
| Conversions | 97 / 1000 (9.70%) | 128 / 1000 (12.80%) |
| Posterior | Beta(98, 904) | Beta(129, 873) |
| Posterior mean | 0.0978 | 0.1287 |
| 95% credible interval | [0.0803, 0.1169] | [0.1087, 0.1501] |

- **P(B > A) = 0.9859**
- **Expected uplift = 32.86%**, 95% credible interval [2.94%, 69.10%]
- **Expected loss of shipping B = 0.00007** conversion-rate points
- **Expected loss of keeping A = 0.03101** conversion-rate points
- **Decision: SHIP B** — P(B > A) exceeds 0.95 and shipping B costs almost
  nothing even if we are wrong.

Note the wide uplift interval: the effect is real (98.6% chance B is
better) but its size is uncertain — anywhere from +3% to +69%. That is
exactly the nuance a p-value hides.

## Plots

![Posterior conversion rates](posterior.svg)

![Distribution of uplift](uplift.svg)

## What I learned

- Conjugacy turns Bayesian updating into arithmetic: the posterior is just
  the prior with the observed successes and failures added in.
- A credible interval is a direct probability statement about the
  parameter; a confidence interval is not.
- Expected loss is a better ship rule than a probability threshold alone:
  it weighs *how wrong* you could be, not just *whether* you could be.
