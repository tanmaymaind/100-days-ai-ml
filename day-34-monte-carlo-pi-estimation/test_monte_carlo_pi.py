# Small checks for Day 34.
# Run: python3 test_monte_carlo_pi.py

import numpy as np
from monte_carlo_pi import estimate_pi

# Check 1: pi estimate must always be between 0 and 4,
# because inside points can never be more than total points.
np.random.seed(1)
pi_value, inside = estimate_pi(1000)
assert 0 <= pi_value <= 4
assert 0 <= inside <= 1000

# Check 2: with many points, estimate should be close to 3.14.
np.random.seed(42)
pi_value, inside = estimate_pi(100000)
assert abs(pi_value - 3.14159) < 0.02

print("all checks passed")
