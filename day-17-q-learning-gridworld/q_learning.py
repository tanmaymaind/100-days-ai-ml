"""Day 17 — Q-Learning from Scratch (tabular reinforcement learning).

An agent learns to cross a 5x5 gridworld with obstacles, using only
NumPy — no gym, no RL library. The environment is written by hand;
the learning rule is the classic Q-learning update.

Grid layout (S = start, G = goal, # = wall, . = free cell):

    . . . . .
    . # . # .
    S . . . .
    . # . # .
    . . . . G

Rules:
  * 4 actions: up, down, left, right. Moving into a wall or off the
    grid leaves the agent in place (still costs a step).
  * Reward: -1 per step, +10 on reaching the goal, -5 for bumping a wall.
  * Episode ends at the goal or after 100 steps.

Q-learning update (Watkins, 1989), applied after every step:

    Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

Actions are chosen epsilon-greedy: with probability epsilon the agent
explores (random action), otherwise it exploits (best Q). Epsilon
decays from 1.0 to 0.05 over training, so the agent explores early and
exploits late.

Run:  python3 q_learning.py
Outputs: learning_curve.svg, policy.svg
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)

# ---------------------------------------------------------------- env
SIZE = 5
START = (2, 0)
GOAL = (4, 4)
WALLS = {(1, 1), (1, 3), (3, 1), (3, 3)}
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
ARROWS = ["↑", "↓", "←", "→"]
N_ACTIONS = 4
MAX_STEPS = 100

ALPHA = 0.1      # learning rate
GAMMA = 0.95     # discount factor
EPS_START = 1.0
EPS_END = 0.05
EPISODES = 3000


def step(state, action):
    """One environment step. Returns (next_state, reward, done)."""
    dr, dc = ACTIONS[action]
    nxt = (state[0] + dr, state[1] + dc)
    if nxt in WALLS or not (0 <= nxt[0] < SIZE and 0 <= nxt[1] < SIZE):
        return state, -5.0, False  # bumped a wall / edge: stay put
    if nxt == GOAL:
        return nxt, 10.0, True
    return nxt, -1.0, False


def greedy_path(Q):
    """Follow the greedy policy from START; returns the visited cells."""
    state, path = START, [START]
    for _ in range(MAX_STEPS):
        action = int(np.argmax(Q[state]))
        state, _, done = step(state, action)
        path.append(state)
        if done:
            break
    return path


def main():
    Q = np.zeros((SIZE, SIZE, N_ACTIONS))
    eps_decay = (EPS_END / EPS_START) ** (1.0 / EPISODES)

    ep_rewards, ep_steps = [], []
    epsilon = EPS_START
    for _ in range(EPISODES):
        state, total, steps = START, 0.0, 0
        for _ in range(MAX_STEPS):
            if RNG.random() < epsilon:
                action = int(RNG.integers(N_ACTIONS))
            else:
                action = int(np.argmax(Q[state]))
            nxt, reward, done = step(state, action)
            best_next = 0.0 if done else float(np.max(Q[nxt]))
            Q[state][action] += ALPHA * (
                reward + GAMMA * best_next - Q[state][action]
            )
            state, total, steps = nxt, total + reward, steps + 1
            if done:
                break
        ep_rewards.append(total)
        ep_steps.append(steps)
        epsilon = max(EPS_END, epsilon * eps_decay)

    rewards = np.asarray(ep_rewards)
    steps = np.asarray(ep_steps)

    # --- measured results -------------------------------------------
    # success = reached the goal (total reward > 0 means the +10
    # outweighed the step penalties on a short path)
    success = (steps < MAX_STEPS).astype(float)
    window = 100
    smooth_reward = np.convolve(
        rewards, np.ones(window) / window, mode="valid"
    )
    smooth_success = np.convolve(
        success, np.ones(window) / window, mode="valid"
    )

    def block_stats(arr, lo, hi):
        return float(np.mean(arr[lo:hi]))

    first100 = block_stats(success, 0, 100)
    mid = block_stats(success, 1400, 1500)
    last100 = block_stats(success, EPISODES - 100, EPISODES)
    avg_steps_last100 = float(np.mean(steps[EPISODES - 100:]))
    avg_reward_last100 = float(np.mean(rewards[EPISODES - 100:]))
    optimal_steps = len(greedy_path(Q)) - 1

    # epsilon-greedy-free check: pure greedy policy, 100 fresh episodes
    greedy_success, greedy_steps = 0, []
    for _ in range(100):
        state, n = START, 0
        for _ in range(MAX_STEPS):
            action = int(np.argmax(Q[state]))
            state, _, done = step(state, action)
            n += 1
            if done:
                greedy_success += 1
                greedy_steps.append(n)
                break

    print(f"Episodes trained:        {EPISODES}")
    print(f"Success rate, eps 1-100: {first100:.0%}")
    print(f"Success rate, eps 1401-1500: {mid:.0%}")
    print(f"Success rate, last 100:  {last100:.0%}")
    print(f"Avg steps (last 100 train eps): {avg_steps_last100:.1f}")
    print(f"Avg reward (last 100 train eps): {avg_reward_last100:.2f}")
    print(f"Greedy policy success:   {greedy_success}/100")
    print(f"Greedy policy avg steps: {np.mean(greedy_steps):.1f}")
    print(f"Greedy path length:      {optimal_steps} steps")
    print(f"Greedy path: {greedy_path(Q)}")
    print(f"Optimal (shortest) path: 6 steps")
    print(f"Final epsilon: {epsilon:.3f}")

    # --- plot 1: learning curve --------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(window, EPISODES + 1)
    ax.plot(xs, smooth_reward, label="Reward / episode (100-ep avg)", color="#2563eb")
    ax.plot(
        xs,
        smooth_success * 10,
        label="Success rate × 10 (100-ep avg)",
        color="#dc2626",
        linestyle="--",
    )
    ax.axhline(5, color="gray", linestyle=":", label="Optimal reward (6 steps: +5)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward / success")
    ax.set_title("Q-Learning on a 5×5 Gridworld — Learning Curve")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("learning_curve.svg")
    plt.close(fig)

    # --- plot 2: learned policy grid ---------------------------------
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(-0.5, SIZE - 0.5)
    ax.set_ylim(SIZE - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for r in range(SIZE):
        for c in range(SIZE):
            if (r, c) in WALLS:
                ax.add_patch(
                    plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#1f2937")
                )
            elif (r, c) == GOAL:
                ax.text(c, r, "G", ha="center", va="center",
                        fontsize=22, fontweight="bold", color="#16a34a")
            elif (r, c) == START:
                ax.text(c, r, "S", ha="center", va="center",
                        fontsize=22, fontweight="bold", color="#2563eb")
            else:
                a = int(np.argmax(Q[r, c]))
                ax.text(c, r, ARROWS[a], ha="center", va="center",
                        fontsize=22, color="#111827")
    path = greedy_path(Q)
    px = [c for _, c in path]
    py = [r for r, _ in path]
    ax.plot(px, py, color="#dc2626", linewidth=2, alpha=0.6,
            marker="o", markersize=4, label="Greedy path")
    ax.set_title("Learned Policy (arrows) + Greedy Path")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.tight_layout()
    fig.savefig("policy.svg")
    plt.close(fig)

    print("Saved learning_curve.svg and policy.svg")


if __name__ == "__main__":
    main()
