# Day 41: Gradient Descent vs Momentum vs Adam
# We use a simple bowl shaped loss: loss = x^2 + 10 * y^2
# The best point is (0, 0), where the loss is 0.
# The y direction is much steeper than the x direction,
# so this is a good small test for optimizers.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def loss(point):
    x = point[0]
    y = point[1]
    return x * x + 10 * y * y


def gradient(point):
    # derivative of x^2 is 2x, derivative of 10y^2 is 20y
    return np.array([2 * point[0], 20 * point[1]])


def run_gradient_descent(start, learning_rate, steps):
    point = start.copy()
    history = [loss(point)]
    for step in range(steps):
        point = point - learning_rate * gradient(point)
        history.append(loss(point))
    return point, history


def run_momentum(start, learning_rate, steps):
    point = start.copy()
    velocity = np.array([0.0, 0.0])
    history = [loss(point)]
    for step in range(steps):
        # keep 90% of the old velocity, add the new gradient step
        velocity = 0.9 * velocity - learning_rate * gradient(point)
        point = point + velocity
        history.append(loss(point))
    return point, history


def run_adam(start, learning_rate, steps):
    point = start.copy()
    m = np.array([0.0, 0.0])   # average of past gradients
    v = np.array([0.0, 0.0])   # average of past squared gradients
    history = [loss(point)]
    for step in range(1, steps + 1):
        grad = gradient(point)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        # bias correction, because m and v start at 0
        m_hat = m / (1 - 0.9 ** step)
        v_hat = v / (1 - 0.999 ** step)
        point = point - learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        history.append(loss(point))
    return point, history


def steps_to_reach(history, target):
    for step in range(len(history)):
        if history[step] < target:
            return step
    return -1   # never reached


start = np.array([5.0, 1.0])
steps = 300

gd_point, gd_history = run_gradient_descent(start, 0.01, steps)
mom_point, mom_history = run_momentum(start, 0.01, steps)
adam_point, adam_history = run_adam(start, 0.2, steps)

print("Start point:", start, "start loss:", round(loss(start), 4))
print()
for name, point, history in [
    ("Gradient Descent", gd_point, gd_history),
    ("Momentum", mom_point, mom_history),
    ("Adam", adam_point, adam_history),
]:
    print(name)
    print("  final point:", np.round(point, 6))
    print("  loss after 10 steps:", round(history[10], 6))
    print("  loss after 50 steps:", round(history[50], 6))
    print("  loss after 300 steps:", round(history[300], 8))
    print("  steps to reach loss < 0.01:", steps_to_reach(history, 0.01))
    print()

# Plot loss against step number. Log scale, because loss becomes very small.
plt.figure(figsize=(8, 5))
plt.plot(gd_history, label="Gradient Descent (lr=0.01)")
plt.plot(mom_history, label="Momentum (lr=0.01)")
plt.plot(adam_history, label="Adam (lr=0.2)")
plt.yscale("log")
plt.xlabel("Step")
plt.ylabel("Loss (log scale)")
plt.title("Day 41: Optimizers on loss = x^2 + 10y^2")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

folder = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["svg.hashsalt"] = "day41"
plt.savefig(os.path.join(folder, "loss_curve.svg"), metadata={"Date": None})
print("Saved loss_curve.svg")
