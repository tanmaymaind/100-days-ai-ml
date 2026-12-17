# Small checks for Day 30. Run: python3 test_apriori.py
from apriori import make_baskets, find_frequent, make_rules

baskets, items = make_baskets()
assert len(baskets) == 300
assert len(items) == 10

frequent = find_frequent(baskets, items, min_support=0.10)
# bread-butter pair should be frequent
assert frozenset(["bread", "butter"]) in frequent
# soap is rare, so it should not be frequent
assert frozenset(["soap"]) not in frequent

rules = make_rules(frequent, len(baskets), min_confidence=0.5)
found = False
for left, right, support, confidence, lift in rules:
    if left == frozenset(["bread"]) and right == frozenset(["butter"]):
        found = True
        assert confidence > 0.6
        assert lift > 1.5
assert found

print("All checks passed.")
