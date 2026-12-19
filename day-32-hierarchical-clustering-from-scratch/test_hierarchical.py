# Small checks for Day 32 hierarchical clustering.
# Run: python3 test_hierarchical.py

import numpy as np
from hierarchical_clustering import make_data, fit, accuracy


def main():
    data, true_labels = make_data(seed=42)

    # 1. We asked for 3 groups, so we should get exactly 3 groups.
    pred_labels, merge_distances = fit(data, 3, "complete")
    assert len(set(pred_labels)) == 3
    print("Check 1 passed: exactly 3 groups found")

    # 2. Every point should be in some group (90 points in total).
    assert len(pred_labels) == 90
    print("Check 2 passed: all 90 points are in a group")

    # 3. Complete linkage should do better than single linkage here.
    single_labels, _ = fit(data, 3, "single")
    assert accuracy(true_labels, pred_labels) > accuracy(
        true_labels, single_labels)
    print("Check 3 passed: complete linkage beats single linkage")

    # 4. 90 points down to 3 groups means 87 joins.
    assert len(merge_distances) == 87
    print("Check 4 passed: 87 joins were made")

    print("All checks passed.")


if __name__ == "__main__":
    main()
