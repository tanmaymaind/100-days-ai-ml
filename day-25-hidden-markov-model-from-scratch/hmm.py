"""Day 25: Hidden Markov Model (HMM) from scratch.

Story: we cannot see the weather directly (hidden state: Sunny / Rainy),
but we see what a friend does each day (observation: Walk / Shop / Clean).
Given the true transition and emission probabilities, can we recover the
hidden weather sequence from the observations alone?

We implement the two classic HMM algorithms with NumPy only:
  1. Forward algorithm  -> P(observations), the likelihood of the data.
  2. Viterbi algorithm  -> the single most likely hidden state sequence.

Everything is computed in log-space so long sequences do not underflow
to zero (probabilities multiply to tiny numbers very quickly).
"""

import os

import matplotlib

matplotlib.use("Agg")  # headless: save plots to files, no display needed
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))

STATES = ["Sunny", "Rainy"]
OBSERVATIONS = ["Walk", "Shop", "Clean"]

# pi[i]    = P(first day's weather is state i)
PI = np.array([0.6, 0.4])
# A[i, j]  = P(tomorrow is state j | today is state i)   (rows sum to 1)
A = np.array([[0.8, 0.2],
              [0.3, 0.7]])
# B[i, k]  = P(observation k | weather is state i)       (rows sum to 1)
B = np.array([[0.6, 0.3, 0.1],   # Sunny: mostly Walk
              [0.1, 0.4, 0.5]])  # Rainy: mostly Clean / Shop


def sample_sequence(n_days, rng):
    """Generate a true weather sequence and the observations it produces."""
    states = np.empty(n_days, dtype=int)
    obs = np.empty(n_days, dtype=int)
    states[0] = rng.choice(2, p=PI)
    obs[0] = rng.choice(3, p=B[states[0]])
    for t in range(1, n_days):
        states[t] = rng.choice(2, p=A[states[t - 1]])
        obs[t] = rng.choice(3, p=B[states[t]])
    return states, obs


def logsumexp(values):
    """log(sum(exp(values))) computed stably by subtracting the max."""
    m = np.max(values)
    return m + np.log(np.sum(np.exp(values - m)))


def forward_log_likelihood(obs):
    """Forward algorithm: log P(obs) under the model, in log-space.

    alpha[t, j] = log P(obs_0..obs_t and state_t = j).
    Each step: alpha[t, j] = log B[j, obs_t]
                              + logsumexp_i(alpha[t-1, i] + log A[i, j]).
    """
    log_pi, log_a, log_b = np.log(PI), np.log(A), np.log(B)
    alpha = log_pi + log_b[:, obs[0]]
    for t in range(1, len(obs)):
        # scores[i, j] = alpha[t-1, i] + log A[i, j]
        scores = alpha[:, None] + log_a
        alpha = np.array([logsumexp(scores[:, j]) for j in range(2)])
        alpha = alpha + log_b[:, obs[t]]
    return logsumexp(alpha)


def viterbi(obs):
    """Viterbi algorithm: most likely hidden state sequence for obs.

    Same recursion as forward, but max instead of logsumexp, plus a
    back-pointer table so we can retrace the winning path at the end.
    Returns (decoded_states, log_probability_of_that_path_and_obs).
    """
    log_pi, log_a, log_b = np.log(PI), np.log(A), np.log(B)
    n = len(obs)
    delta = log_pi + log_b[:, obs[0]]          # best score ending in each state
    back = np.zeros((n, 2), dtype=int)         # back[t, j] = best previous state
    for t in range(1, n):
        scores = delta[:, None] + log_a        # scores[i, j]: i -> j
        back[t] = np.argmax(scores, axis=0)    # best i for each j
        delta = np.max(scores, axis=0) + log_b[:, obs[t]]
    path = np.empty(n, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(n - 2, -1, -1):             # walk the back-pointers home
        path[t] = back[t + 1, path[t + 1]]
    return path, float(np.max(delta))


def main():
    rng = np.random.default_rng(SEED)
    n_days = 200
    true_states, obs = sample_sequence(n_days, rng)

    decoded, path_log_prob = viterbi(obs)
    log_lik = forward_log_likelihood(obs)
    accuracy = float(np.mean(decoded == true_states))

    # Baseline: always guess the more common true state.
    majority = int(np.bincount(true_states).argmax())
    baseline = float(np.mean(true_states == majority))

    print(f"Days simulated            : {n_days}")
    print(f"True Sunny days           : {int(np.sum(true_states == 0))}")
    print(f"True Rainy days           : {int(np.sum(true_states == 1))}")
    print(f"Observation counts        : " +
          ", ".join(f"{name}={int(np.sum(obs == k))}"
                    for k, name in enumerate(OBSERVATIONS)))
    print(f"Forward log-likelihood    : {log_lik:.2f} "
          f"(per day {log_lik / n_days:.3f})")
    print(f"Viterbi path log-prob     : {path_log_prob:.2f}")
    print(f"Decoding accuracy         : {accuracy:.1%} "
          f"({int(np.sum(decoded == true_states))}/{n_days} days correct)")
    print(f"Majority-class baseline   : {baseline:.1%} "
          f"(always guess {STATES[majority]})")
    print("First 14 days (true -> decoded | observed):")
    for t in range(14):
        mark = " " if decoded[t] == true_states[t] else "  <-- wrong"
        print(f"  day {t + 1:2d}: {STATES[true_states[t]]:5s} -> "
              f"{STATES[decoded[t]]:5s} | {OBSERVATIONS[obs[t]]}{mark}")

    # ---- Plot 1: true vs decoded weather over the first 60 days ----
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    days = np.arange(60)
    for ax, seq, title in zip(axes, [true_states, decoded],
                              ["True hidden weather", "Viterbi-decoded weather"]):
        ax.step(days, seq[:60], where="mid", color="#2563eb", linewidth=1.8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(STATES)
        ax.set_ylim(-0.4, 1.4)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
    wrong = np.where(decoded[:60] != true_states[:60])[0]
    axes[1].scatter(wrong, decoded[wrong], color="#dc2626", zorder=5,
                    label=f"wrong day ({len(wrong)} of 60)")
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].set_xlabel("Day")
    fig.suptitle(f"HMM decoding: {accuracy:.1%} of {n_days} days recovered",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "decoding.svg"))
    plt.close(fig)

    # ---- Plot 2: the emission matrix B as a heatmap ----
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    img = ax.imshow(B, cmap="Blues", vmin=0, vmax=0.65)
    ax.set_xticks(range(3), OBSERVATIONS)
    ax.set_yticks(range(2), STATES)
    ax.set_xlabel("Observation (what we see)")
    ax.set_ylabel("Hidden state (weather)")
    ax.set_title("Emission probabilities B[state, observation]")
    for i in range(2):
        for k in range(3):
            ax.text(k, i, f"{B[i, k]:.1f}", ha="center", va="center",
                    color="white" if B[i, k] > 0.35 else "black", fontsize=12)
    fig.colorbar(img, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "emission_matrix.svg"))
    plt.close(fig)
    print("Saved decoding.svg and emission_matrix.svg")


if __name__ == "__main__":
    main()
