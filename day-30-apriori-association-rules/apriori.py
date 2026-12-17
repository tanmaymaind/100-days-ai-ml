# Day 30: Apriori association rules from scratch
# Idea: shop baskets dekh kar seekho ki kaun si cheezein aksar saath bikti hain.
# Example rule: bread -> butter, matlab bread lene wale aksar butter bhi lete hain.

import itertools
import random
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_baskets(total=300, seed=42):
    # Synthetic shop data. Kuch patterns jaan-bujh kar rakhe hain,
    # taaki rules mil sakein. Baaki items random aate hain.
    random.seed(seed)
    items = ["bread", "butter", "milk", "cereal", "tea", "sugar",
             "rice", "dal", "soap", "shampoo"]
    baskets = []
    for i in range(total):
        basket = set()
        # pattern 1: bread ke saath butter
        if random.random() < 0.45:
            basket.add("bread")
            if random.random() < 0.80:
                basket.add("butter")
        # pattern 2: milk ke saath cereal
        if random.random() < 0.40:
            basket.add("milk")
            if random.random() < 0.75:
                basket.add("cereal")
        # pattern 3: tea ke saath sugar
        if random.random() < 0.35:
            basket.add("tea")
            if random.random() < 0.70:
                basket.add("sugar")
        # pattern 4: rice ke saath dal
        if random.random() < 0.30:
            basket.add("rice")
            if random.random() < 0.65:
                basket.add("dal")
        # kuch random items bhi daal do
        for item in items:
            if random.random() < 0.08:
                basket.add(item)
        if len(basket) == 0:
            basket.add(random.choice(items))
        baskets.append(basket)
    return baskets, items


def count_itemsets(baskets, candidates):
    # Har candidate kitni baskets me aaya, ye gin lo.
    counts = Counter()
    for basket in baskets:
        for cand in candidates:
            if cand.issubset(basket):
                counts[cand] += 1
    return counts


def find_frequent(baskets, items, min_support):
    # Apriori ka simple rule: jo set frequent nahi hai,
    # uska bada set bhi frequent nahi ho sakta. Isliye level by level badho.
    total = len(baskets)
    min_count = min_support * total
    all_frequent = {}

    # level 1: single items
    candidates = [frozenset([item]) for item in items]
    counts = count_itemsets(baskets, candidates)
    frequent = {}
    for cand, count in counts.items():
        if count >= min_count:
            frequent[cand] = count
    all_frequent.update(frequent)
    print("Level 1 frequent items:", len(frequent))

    # level 2 and 3: sirf frequent items se bade sets banao
    for size in [2, 3]:
        good_items = set()
        for itemset in frequent:
            good_items.update(itemset)
        candidates = [frozenset(combo)
                      for combo in itertools.combinations(sorted(good_items), size)]
        counts = count_itemsets(baskets, candidates)
        frequent = {}
        for cand, count in counts.items():
            if count >= min_count:
                frequent[cand] = count
        all_frequent.update(frequent)
        print("Level", size, "frequent itemsets:", len(frequent))
        if len(frequent) == 0:
            break

    return all_frequent


def make_rules(frequent, total, min_confidence=0.5):
    # Rule A -> B ke liye:
    # support    = A aur B saath kitni baar aaye / total baskets
    # confidence = A aaya to B bhi aaya, kitni baar
    # lift       = confidence / B ka support. 1 se zyada matlab asli connection.
    rules = []
    for itemset, count in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for left in itertools.combinations(sorted(itemset), r):
                left = frozenset(left)
                right = itemset - left
                if left not in frequent or right not in frequent:
                    continue
                support = count / total
                confidence = count / frequent[left]
                lift = confidence / (frequent[right] / total)
                if confidence >= min_confidence:
                    rules.append((left, right, support, confidence, lift))
    # sabse zyada lift wale rules pehle
    rules.sort(key=lambda rule: rule[4], reverse=True)
    return rules


def main():
    baskets, items = make_baskets()
    total = len(baskets)
    print("Total baskets:", total)
    print("Items:", items)
    print()

    frequent = find_frequent(baskets, items, min_support=0.10)
    print()
    print("Frequent itemsets (support >= 10%):")
    sorted_sets = sorted(frequent.items(), key=lambda x: x[1], reverse=True)
    for itemset, count in sorted_sets:
        print(" ", sorted(itemset), "count =", count,
              "support =", round(count / total, 3))

    rules = make_rules(frequent, total, min_confidence=0.5)
    print()
    print("Rules (confidence >= 50%), lift ke order me:")
    for left, right, support, confidence, lift in rules:
        print(" ", sorted(left), "->", sorted(right),
              "| support =", round(support, 3),
              "| confidence =", round(confidence, 3),
              "| lift =", round(lift, 2))

    # Top rules ka simple bar plot (lift)
    top = rules[:8]
    labels = []
    lifts = []
    for left, right, support, confidence, lift in top:
        labels.append("+".join(sorted(left)) + " -> " + "+".join(sorted(right)))
        lifts.append(lift)

    plt.figure(figsize=(9, 5))
    plt.barh(labels[::-1], lifts[::-1], color="steelblue")
    plt.axvline(1.0, color="red", linestyle="--", label="lift = 1 (no connection)")
    plt.xlabel("Lift")
    plt.title("Day 30: Top association rules by lift")
    plt.legend()
    plt.tight_layout()
    plt.savefig("rules_lift.svg")
    print()
    print("Plot saved: rules_lift.svg")


if __name__ == "__main__":
    main()
