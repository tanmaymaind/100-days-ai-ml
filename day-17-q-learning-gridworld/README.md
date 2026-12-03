# Day 17 — Q-Learning from Scratch

Tabular reinforcement learning with NumPy only — no gym, no RL library.

## The idea

So far in this series the model has always learned from *labelled*
examples: input in, correct answer given. Reinforcement learning is
different — there are no labels. An **agent** wanders around an
environment, tries actions, and only gets a **reward** signal: −1 for
every step, +10 for reaching the goal, −5 for bumping into a wall.
Nobody tells it the right move; it has to discover the route by trial
and error, and remember what worked.

Q-learning (Watkins, 1989) is the simplest way to do that. The agent
keeps a table `Q(s, a)` — "how good is it to take action `a` in state
`s`?" — and improves it after every single step, using the reward it
just got plus its own best guess about the future:

```
Q(s, a) ← Q(s, a) + α · (r + γ · max_a' Q(s', a') − Q(s, a))
```

The bracket is the **TD error**: the difference between what the agent
expected and what actually happened (reward + discounted value of the
next state). If the step turned out better than expected, that
state-action pair gets a boost; if worse, it gets knocked down.

## The maths (brief)

- `α = 0.1` — learning rate: how much each new experience moves the
  estimate. Small α is stable but slow; large α chases noise.
- `γ = 0.95` — discount factor: a reward one step away is worth 0.95
  of a reward now. γ < 1 makes the agent prefer *short* routes — a
  reward 6 steps away is worth 0.95⁶ ≈ 0.74 of its face value, so
  dawdling costs value even before the −1 step penalties.
- `ε-greedy` action selection: with probability ε the agent picks a
  random action (explore), otherwise the best Q (exploit). ε decays
  from 1.0 to 0.05 over 3,000 episodes — pure exploration at the start,
  almost pure exploitation by the end. Without exploration the agent
  would just repeat its first lucky route forever; without decay it
  would never settle down.
- The Q-table here has 5 × 5 states × 4 actions = 100 numbers. That
  is the whole "model" — small enough to print, big enough to learn a
  real policy. (For large state spaces this table explodes, which is
  exactly why deep Q-networks exist — a later day.)

## The environment

A 5×5 gridworld, written by hand:

```
. . . . .
. # . # .
S . . . .
. # . # .
. . . . G
```

`S` = start (2, 0), `G` = goal (4, 4), `#` = wall. Four actions: up,
down, left, right. Walking into a wall or off the edge leaves the
agent in place and costs −5. Every step costs −1, so the agent is
pushed to be quick. The shortest route is 6 steps (down, down, right,
right, right, right — along the bottom row), worth `5 × (−1) + 10 =
+5` total reward. Episodes cap at 100 steps.

## How to run

```bash
python3 q_learning.py
```

Outputs `learning_curve.svg` and `policy.svg`.

## Results (measured, seed 42)

| | Episodes 1–100 | Episodes 1401–1500 | Last 100 |
|---|---|---|---|
| Success rate (reached goal) | 74% | 100% | 100% |

Even in the first 100 episodes the agent stumbles onto the goal 74%
of the time — a random walk on a small grid finds it often, but the
early "successes" are lucky wanderings, not a plan. By episode 1,500
the success rate is a flat 100%.

| Metric | Value |
|---|---|
| Avg steps, last 100 training episodes | 6.3 |
| Avg reward, last 100 training episodes | +3.98 |
| Greedy policy (ε = 0) success, 100 fresh episodes | 100/100 |
| Greedy policy avg steps | 6.0 |
| Greedy path | (2,0) → (3,0) → (4,0) → (4,1) → (4,2) → (4,3) → (4,4) |

The learned greedy policy takes exactly the 6-step shortest route —
it is **optimal**. The training average (6.3 steps, +3.98 reward) is
slightly worse than the optimum (+5) only because ε = 0.05 still makes
the agent take a random step 5% of the time, occasionally bumping a
wall (−5) or wandering off-route.

The learning curve shows the two phases clearly: a fast climb in the
first few hundred episodes as the agent discovers the goal exists,
then a long plateau at the optimal reward as ε decays and the policy
stops changing.

## What I learned

- Q-learning needs no model of the world — the agent never knows the
  grid layout, the wall positions, or the reward rules in advance. It
  learns all of it from raw experience, one step at a time.
- The −1 step penalty is doing real work: without it, any route to
  the goal would score the same (+10) and the agent would have no
  reason to be quick. Shaping the reward *is* shaping the behaviour.
- Exploration and exploitation are genuinely in tension: ε = 1
  explores everything and learns nothing stable; ε = 0 from the start
  would lock in the first route found, good or bad. Decaying ε is the
  simple fix.
- The whole "model" is 100 numbers in a table — and it solves the
  task perfectly. Tabular methods are the right baseline before
  reaching for a neural network.

![Q-learning learning curve](learning_curve.svg)

![Learned policy and greedy path](policy.svg)
