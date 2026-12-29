# Small checks for Day 41. Run: python3 test_optimizers.py

import numpy as np
from optimizers import loss, gradient, run_gradient_descent, run_momentum, steps_to_reach

# loss at the best point (0, 0) should be 0
assert loss(np.array([0.0, 0.0])) == 0

# gradient at (1, 1) should be [2, 20]
grad = gradient(np.array([1.0, 1.0]))
assert grad[0] == 2 and grad[1] == 20

# momentum should reach loss < 0.01 in fewer steps than gradient descent
start = np.array([5.0, 1.0])
_, gd_history = run_gradient_descent(start, 0.01, 300)
_, mom_history = run_momentum(start, 0.01, 300)
assert steps_to_reach(mom_history, 0.01) < steps_to_reach(gd_history, 0.01)

print("All checks passed")
