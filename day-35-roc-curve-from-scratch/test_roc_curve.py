# Small checks for Day 35. Run: python3 test_roc_curve.py

from roc_curve import make_data, rates_at_threshold, roc_points, auc_score

labels, scores = make_data()

# Data shape checks
assert len(labels) == 200
assert len(scores) == 200
assert min(scores) >= 0 and max(scores) <= 1

# At a very high threshold, nothing is predicted positive
tp, fp, tn, fn, tpr, fpr = rates_at_threshold(labels, scores, 1.01)
assert tp == 0 and fp == 0 and tpr == 0 and fpr == 0

# At threshold 0, everything is predicted positive
tp, fp, tn, fn, tpr, fpr = rates_at_threshold(labels, scores, 0.0)
assert tn == 0 and fn == 0 and tpr == 1 and fpr == 1

# AUC must be between 0 and 1, and better than random here
thresholds, fpr_list, tpr_list = roc_points(labels, scores)
auc = auc_score(fpr_list, tpr_list)
assert 0 <= auc <= 1
assert auc > 0.5

print("All checks passed. AUC =", round(auc, 4))
