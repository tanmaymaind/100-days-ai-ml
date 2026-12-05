"""
Day 19 — Bayesian A/B Testing from Scratch (Beta-Binomial model)
=================================================================
A frequentist A/B test (Day 6) answers "is the difference significant?".
A Bayesian A/B test answers the question a product team actually asks:
"what is the probability that variant B is better than A, and by how much?"

Model
-----
Each visitor converts with some unknown probability p. With n visitors and
k conversions, the likelihood is Binomial(n, p). We put a Beta(a, b) prior
on p. The Beta distribution is the *conjugate* prior for the Binomial, so
the posterior is again a Beta distribution — no MCMC needed:

    prior:      p ~ Beta(a, b)
    likelihood: k ~ Binomial(n, p)
    posterior:  p | data ~ Beta(a + k, b + n - k)

We use the flat prior Beta(1, 1) (uniform on [0, 1]) for both arms, then
draw Monte-Carlo samples from the two posteriors to answer:

  * P(B > A)            — probability variant B beats control A
  * expected uplift     — E[(p_B - p_A) / p_A]
  * 95% credible intervals for p_A, p_B and the uplift
  * expected loss of shipping B (and of sticking with A)

Expected loss of a decision = how much conversion rate you expect to give
up if you are wrong. A common ship rule: ship B when P(B > A) > 0.95 AND
the expected loss of shipping B is small.

Data: synthetic, fixed seed (rng = 19). Control converts at 10%, variant
at 12%, 1,000 visitors each — a realistic small effect that a frequentist
test at this sample size would call "not significant".

Run:
    python3 bayesian_ab_test.py
Outputs:
    posterior.svg   — posterior densities of p_A and p_B
    uplift.svg      — distribution of the relative uplift (p_B - p_A)/p_A
"""

import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 19
N_SAMPLES = 200_000

# ---------------------------------------------------------------- data
rng = np.random.default_rng(SEED)
N_A, P_A_TRUE = 1_000, 0.10
N_B, P_B_TRUE = 1_000, 0.12
k_a = int(rng.binomial(N_A, P_A_TRUE))  # conversions in control
k_b = int(rng.binomial(N_B, P_B_TRUE))  # conversions in variant

# ------------------------------------------------- Beta-Binomial update
# flat prior Beta(1, 1) -> posterior Beta(1 + k, 1 + n - k)
A_POST = (1 + k_a, 1 + N_A - k_a)
B_POST = (1 + k_b, 1 + N_B - k_b)

# ------------------------------------------------- Monte-Carlo posterior
p_a = rng.beta(A_POST[0], A_POST[1], size=N_SAMPLES)
p_b = rng.beta(B_POST[0], B_POST[1], size=N_SAMPLES)
uplift = (p_b - p_a) / p_a  # relative uplift of B over A


def beta_pdf(x, a, b):
    """Beta(a, b) density, computed with lgamma (numpy has no gammaln)."""
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    with np.errstate(divide="ignore"):
        return np.exp(
            log_norm + (a - 1) * np.log(x) + (b - 1) * np.log(1 - x)
        )


def ci(samples, level=0.95):
    lo = (1 - level) / 2 * 100
    hi = (1 + level) / 2 * 100
    return np.percentile(samples, [lo, hi])


# ------------------------------------------------------------ results
prob_b_better = float(np.mean(p_b > p_a))
exp_uplift = float(np.mean(uplift))
uplift_ci = ci(uplift)
# expected loss: if we ship B but A was actually better, we lose (p_A - p_B)
loss_ship_b = float(np.mean(np.maximum(p_a - p_b, 0)))
loss_keep_a = float(np.mean(np.maximum(p_b - p_a, 0)))

print(f"Control A: {k_a}/{N_A} conversions  (rate {k_a / N_A:.4f})")
print(f"Variant B: {k_b}/{N_B} conversions  (rate {k_b / N_B:.4f})")
print(f"Posterior A: Beta{A_POST}, mean {np.mean(p_a):.4f}, "
      f"95% CI [{ci(p_a)[0]:.4f}, {ci(p_a)[1]:.4f}]")
print(f"Posterior B: Beta{B_POST}, mean {np.mean(p_b):.4f}, "
      f"95% CI [{ci(p_b)[0]:.4f}, {ci(p_b)[1]:.4f}]")
print(f"P(B > A)          = {prob_b_better:.4f}")
print(f"Expected uplift   = {exp_uplift * 100:.2f}%")
print(f"Uplift 95% CI     = [{uplift_ci[0] * 100:.2f}%, {uplift_ci[1] * 100:.2f}%]")
print(f"Expected loss (ship B) = {loss_ship_b:.5f}  (conversion-rate points)")
print(f"Expected loss (keep A) = {loss_keep_a:.5f}  (conversion-rate points)")
print(f"Decision: {'SHIP B' if prob_b_better > 0.95 else 'KEEP TESTING / KEEP A'} "
      f"(P(B>A) {'>' if prob_b_better > 0.95 else '<='} 0.95)")

# --------------------------------------------------------------- plots
x = np.linspace(0.05, 0.20, 400)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(x, beta_pdf(x, *A_POST), label=f"Control A  Beta{A_POST}", lw=2)
ax.plot(x, beta_pdf(x, *B_POST), label=f"Variant B  Beta{B_POST}", lw=2)
ax.fill_between(x, beta_pdf(x, *A_POST), alpha=0.15)
ax.fill_between(x, beta_pdf(x, *B_POST), alpha=0.15)
ax.axvline(k_a / N_A, ls="--", c="C0", alpha=0.6, label="observed rate A")
ax.axvline(k_b / N_B, ls="--", c="C1", alpha=0.6, label="observed rate B")
ax.set_xlabel("conversion rate p")
ax.set_ylabel("posterior density")
ax.set_title("Posterior conversion rates (flat Beta(1,1) prior)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("posterior.svg", format="svg")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(uplift * 100, bins=80, density=True, alpha=0.7,
        color="C2", edgecolor="white", linewidth=0.3)
ax.axvline(0, color="black", lw=1)
ax.axvline(uplift_ci[0] * 100, ls="--", color="C3", label="95% CI bounds")
ax.axvline(uplift_ci[1] * 100, ls="--", color="C3")
ax.axvline(exp_uplift * 100, color="C3", lw=2, label="expected uplift")
ax.set_xlabel("relative uplift of B over A (%)")
ax.set_ylabel("density")
ax.set_title(f"Distribution of uplift — P(B > A) = {prob_b_better:.3f}")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("uplift.svg", format="svg")
plt.close(fig)

print("Plots saved: posterior.svg, uplift.svg")
