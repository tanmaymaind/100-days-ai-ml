# Day 25 — Hidden Markov Model from Scratch

## The idea

Some things we care about are **hidden** — we only see their effects.
Classic example: you can't see the weather (Sunny / Rainy), but you can
see what your friend does each day (Walk / Shop / Clean). Sunny days
usually mean Walk, rainy days usually mean Clean, but never with
certainty. A **Hidden Markov Model (HMM)** is the maths for exactly this:
a hidden state that changes day to day, producing observations we can see.

HMMs are the backbone of speech recognition, part-of-speech tagging,
gene finding in bioinformatics, and gesture recognition.

## The maths in brief

Three ingredients define the model:

- **π (pi)** — probability of the first day's state: `[0.6, 0.4]`
- **A** — transition matrix, `A[i, j] = P(tomorrow j | today i)`.
  Weather is "sticky": Sunny→Sunny is 0.8, Rainy→Rainy is 0.7.
- **B** — emission matrix, `B[i, k] = P(observation k | state i)`.
  Sunny emits Walk with 0.6; Rainy emits Clean with 0.5.

Two questions, two algorithms (both dynamic programming, both done in
**log-space** so 200 multiplied probabilities don't underflow to zero):

1. **Forward algorithm** — "How likely is this observation sequence?"
   Keep `α[t, j] = P(obs up to t, state_t = j)` and update:
   `α[t, j] = B[j, obs_t] · Σ_i α[t-1, i] · A[i, j]`.
   In log-space the sum becomes a **logsumexp**.
2. **Viterbi algorithm** — "What is the single most likely weather
   sequence?" Same recursion, but `max` instead of sum, plus a
   back-pointer table to retrace the winning path at the end.

The only difference between the two is sum vs max — that one change turns
"total probability of the data" into "best explanation of the data".

## How to run

```bash
python3 hmm.py
```

Needs only NumPy and matplotlib. Fixed seed (42), so results repeat.

## Results (real measured output)

Simulated 200 days from the true model, then decoded the weather from
observations alone:

| Quantity | Value |
|---|---|
| True Sunny / Rainy days | 126 / 74 |
| Observations Walk / Shop / Clean | 82 / 65 / 53 |
| Forward log-likelihood | −211.98 (−1.060 per day) |
| Viterbi path log-probability | −246.93 |
| **Decoding accuracy** | **82.5% (165/200 days)** |
| Majority baseline (always Sunny) | 63.0% |

The decoder recovers the hidden weather on 82.5% of days — far above the
63% "always guess Sunny" baseline — even though it never sees the weather
once. The mistakes cluster where you'd expect: a Sunny day that happens
to emit Clean (only 10% likely, but it happens) inside a rainy stretch
gets absorbed into the surrounding Rainy run, because the sticky
transition matrix prefers not to flip twice for one odd observation.

Note the Viterbi path log-probability (−246.93) is *lower* than the
forward log-likelihood (−211.98): the forward number sums over **all**
2²⁰⁰ possible weather sequences, while Viterbi keeps only the single best
one. The gap between them is exactly the probability mass spread over
the other explanations.

## Plots

- `decoding.svg` — true vs decoded weather for the first 60 days,
  wrong days marked in red.
- `emission_matrix.svg` — the B matrix as a heatmap: what each hidden
  state tends to emit.

## What I learned

- An HMM is just three probability tables plus dynamic programming;
  forward and Viterbi are the same recursion with sum swapped for max.
- Log-space is not optional for sequences: 200 days of probabilities
  around 0.5 multiply to ~10⁻⁶⁰, and longer sequences underflow double
  precision entirely. logsumexp keeps it stable.
- "Sticky" transitions act like smoothing — the model would rather call
  one odd day wrong than flip the weather twice, which is usually right.
