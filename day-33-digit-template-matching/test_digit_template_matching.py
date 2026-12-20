# Small checks for Day 33.
# Run: python3 test_digit_template_matching.py

import numpy as np
from digit_template_matching import make_templates, predict, add_noise

templates = make_templates()

# Check 1: there are 10 templates and each one is 7x5.
assert len(templates) == 10
for template in templates:
    assert template.shape == (7, 5)

# Check 2: a clean digit must match itself.
for digit in range(10):
    assert predict(templates[digit], templates) == digit

# Check 3: with 0 noise, the picture does not change.
rng = np.random.default_rng(1)
same = add_noise(templates[3], 0.0, rng)
assert np.array_equal(same, templates[3])

print("all checks passed")
