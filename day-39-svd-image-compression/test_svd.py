# Small checks for Day 39.
# Run: python3 test_svd.py

import numpy as np
from svd_image_compression import make_image, compress


image = make_image()

# Check 1: image shape and pixel range.
assert image.shape == (64, 64)
assert image.min() >= 0
assert image.max() <= 1

# Check 2: bigger rank should give smaller error.
small_2, _ = compress(image, 2)
small_10, _ = compress(image, 10)
error_2 = np.mean((image - small_2) ** 2)
error_10 = np.mean((image - small_10) ** 2)
assert error_10 < error_2

# Check 3: rank 64 should rebuild the image almost exactly.
full, _ = compress(image, 64)
assert np.mean((image - full) ** 2) < 1e-20

print("All checks passed.")
print("Rank 2 error:", round(float(error_2), 6))
print("Rank 10 error:", round(float(error_10), 6))
