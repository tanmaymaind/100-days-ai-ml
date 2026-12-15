# Small checks for Day 28.
# Run: python3 test_isolation_forest.py

import numpy as np

from isolation_forest import (
    average_path_length,
    get_scores,
    make_data,
    make_forest,
    precision_recall_f1,
    roc_auc,
)


# c(n) should become bigger when n becomes bigger.
assert average_path_length(1) == 0.0
assert average_path_length(2) == 1.0
assert average_path_length(256) > average_path_length(16)
print("ok - average path length")

# Every score should be between 0 and 1.
rng = np.random.default_rng(0)
data, labels = make_data(rng, 200, 20)
trees, sample_size = make_forest(data, total_trees=20, seed=0)
scores = get_scores(trees, sample_size, data)
assert len(scores) == len(data)
assert scores.min() > 0
assert scores.max() < 1
print("ok - score range")

# A far point should get a higher score than the centre point.
rng = np.random.default_rng(1)
data = rng.normal(loc=0.0, scale=0.5, size=(300, 2))
trees, sample_size = make_forest(data, total_trees=50, seed=1)
scores = get_scores(trees, sample_size, np.array([[0.0, 0.0], [8.0, 8.0]]))
assert scores[1] > scores[0]
assert scores[1] > 0.5
print("ok - far point")

# Simple AUC checks.
labels = np.array([0, 0, 1, 1])
assert roc_auc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
assert roc_auc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
assert roc_auc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
print("ok - ROC-AUC")

# One correct, one false alarm and one missed anomaly.
labels = np.array([1, 1, 0, 0])
predicted = np.array([1, 0, 1, 0])
precision, recall, f1 = precision_recall_f1(labels, predicted)
assert precision == 0.5
assert recall == 0.5
assert f1 == 0.5
print("ok - precision, recall and F1")

print("All checks passed.")
