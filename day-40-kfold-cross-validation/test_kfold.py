# small checks for Day 40

from kfold_cross_validation import make_folds, cross_validate, k_values, mean_scores

# 300 points in 5 folds = 60 points in each fold
folds = make_folds(300, 5)
assert len(folds) == 5
for fold in folds:
    assert len(fold) == 60

# every point should come in exactly one fold
all_index = []
for fold in folds:
    all_index = all_index + fold
assert sorted(all_index) == list(range(300))

# each k should give 5 scores between 0 and 1
scores = cross_validate(5)
assert len(scores) == 5
for score in scores:
    assert 0 <= score <= 1

# best k from the run should be 5
best_index = mean_scores.index(max(mean_scores))
assert k_values[best_index] == 5

print("All checks passed")
