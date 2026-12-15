# Day 28 - Isolation Forest from scratch
# Only numpy and matplotlib are used.
#
# Main idea: a normal point is inside a crowd, so random cuts take many
# steps to make it alone. An anomaly is far from the crowd, so it becomes
# alone in a few steps. A short average depth gives a high anomaly score.

import math
import os

import matplotlib

matplotlib.use("Agg")  # save plots in files, do not open a window
import matplotlib.pyplot as plt
import numpy as np

folder = os.path.dirname(os.path.abspath(__file__))


def make_data(rng, normal_count, anomaly_count):
    # Normal points are in two groups.
    half = normal_count // 2
    group1 = rng.normal(loc=(-2.0, -1.0), scale=0.7, size=(half, 2))
    group2 = rng.normal(
        loc=(2.0, 1.5), scale=0.7, size=(normal_count - half, 2)
    )
    normal = np.vstack([group1, group2])

    # Anomalies can come anywhere in this square.
    anomaly = rng.uniform(low=-6.0, high=6.0, size=(anomaly_count, 2))

    data = np.vstack([normal, anomaly])
    labels = np.array([0] * normal_count + [1] * anomaly_count)

    # Mix all points, otherwise anomalies will stay at the end.
    order = rng.permutation(len(data))
    return data[order], labels[order]


def average_path_length(n):
    # This is c(n) from the Isolation Forest paper.
    # It is the normal average depth for n points.
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0

    harmonic = math.log(n - 1) + 0.5772156649
    return 2.0 * harmonic - 2.0 * (n - 1) / n


def build_tree(data, depth, max_depth, rng):
    total = len(data)

    # Stop when the depth limit is reached or only one point is left.
    if depth >= max_depth or total <= 1:
        return {"leaf": True, "size": total}

    # Choose x or y randomly, then choose a random cut value.
    feature = rng.integers(data.shape[1])
    low = data[:, feature].min()
    high = data[:, feature].max()
    if low == high:
        return {"leaf": True, "size": total}

    cut = rng.uniform(low, high)
    left_points = data[:, feature] < cut

    # If all points go to one side, this cut is not useful.
    if left_points.all() or not left_points.any():
        return {"leaf": True, "size": total}

    tree = {}
    tree["leaf"] = False
    tree["feature"] = feature
    tree["cut"] = cut
    tree["left"] = build_tree(data[left_points], depth + 1, max_depth, rng)
    tree["right"] = build_tree(data[~left_points], depth + 1, max_depth, rng)
    return tree


def path_length(tree, point, depth=0):
    # At a leaf, add an estimate for the points still left together.
    if tree["leaf"]:
        return depth + average_path_length(tree["size"])

    if point[tree["feature"]] < tree["cut"]:
        return path_length(tree["left"], point, depth + 1)
    return path_length(tree["right"], point, depth + 1)


def make_forest(data, total_trees=100, sample_size=256, seed=42):
    rng = np.random.default_rng(seed)
    sample_size = min(sample_size, len(data))
    max_depth = math.ceil(math.log2(sample_size))

    trees = []
    for i in range(total_trees):
        rows = rng.choice(len(data), size=sample_size, replace=False)
        tree = build_tree(data[rows], 0, max_depth, rng)
        trees.append(tree)

    return trees, sample_size


def get_scores(trees, sample_size, data):
    scores = []

    for point in data:
        total_depth = 0
        for tree in trees:
            total_depth = total_depth + path_length(tree, point)

        average_depth = total_depth / len(trees)
        score = 2.0 ** (-average_depth / average_path_length(sample_size))
        scores.append(score)

    return np.array(scores)


def roc_auc(labels, scores):
    # Check every anomaly against every normal point.
    # AUC is how often the anomaly gets the higher score.
    good = 0
    total = 0

    for i in range(len(labels)):
        if labels[i] != 1:
            continue
        for j in range(len(labels)):
            if labels[j] != 0:
                continue

            total = total + 1
            if scores[i] > scores[j]:
                good = good + 1
            elif scores[i] == scores[j]:
                good = good + 0.5

    return good / total


def precision_recall_f1(labels, predicted):
    correct = 0       # anomaly, and we said anomaly
    false_alarm = 0   # normal, but we said anomaly
    missed = 0        # anomaly, but we said normal

    for i in range(len(labels)):
        if predicted[i] == 1 and labels[i] == 1:
            correct = correct + 1
        elif predicted[i] == 1 and labels[i] == 0:
            false_alarm = false_alarm + 1
        elif predicted[i] == 0 and labels[i] == 1:
            missed = missed + 1

    if correct + false_alarm == 0:
        precision = 0.0
    else:
        precision = correct / (correct + false_alarm)

    if correct + missed == 0:
        recall = 0.0
    else:
        recall = correct / (correct + missed)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def main():
    rng = np.random.default_rng(42)

    # Training labels are not given to the model.
    train_data, train_labels = make_data(rng, 450, 50)
    test_data, test_labels = make_data(rng, 900, 100)

    trees, sample_size = make_forest(train_data)
    scores = get_scores(trees, sample_size, test_data)

    auc = roc_auc(test_labels, scores)
    print("Test points:", len(test_data))
    print("Anomalies in test data:", int(test_labels.sum()))
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Average normal score: {scores[test_labels == 0].mean():.4f}")
    print(f"Average anomaly score: {scores[test_labels == 1].mean():.4f}")

    # Try different flag rates. For example, 8% means the 80 points
    # with the highest scores are called anomalies.
    print("\nFlag rate | precision | recall | F1")
    rates = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
    precisions = []
    recalls = []
    f1_scores = []
    best_f1 = 0
    best_rate = 0

    sorted_scores = sorted(scores, reverse=True)
    for rate in rates:
        count = int(round(rate * len(scores)))
        cut_score = sorted_scores[count - 1]

        predicted = []
        for score in scores:
            if score >= cut_score:
                predicted.append(1)
            else:
                predicted.append(0)

        precision, recall, f1 = precision_recall_f1(test_labels, predicted)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        print(f"{rate:5.0%}     | {precision:.3f}     | {recall:.3f}  | {f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_rate = rate

    print(f"\nBest F1 is {best_f1:.3f} at {best_rate:.0%} flag rate.")
    print("The true anomaly rate is 10%.")

    # Check if more trees keep improving the result.
    print("\nTrees | ROC-AUC")
    tree_counts = [1, 5, 10, 25, 50, 100, 200]
    auc_values = []
    for total_trees in tree_counts:
        trees, sample_size = make_forest(train_data, total_trees=total_trees)
        result = get_scores(trees, sample_size, test_data)
        auc = roc_auc(test_labels, result)
        auc_values.append(auc)
        print(f"{total_trees:4d}  | {auc:.4f}")

    # First plot: all test points and their scores.
    plt.figure(figsize=(7, 5.5))
    plot = plt.scatter(
        test_data[:, 0], test_data[:, 1], c=scores, cmap="viridis",
        s=14, alpha=0.85
    )
    plt.scatter(
        test_data[test_labels == 1, 0],
        test_data[test_labels == 1, 1],
        facecolors="none", edgecolors="red", s=70, linewidths=0.8,
        label="true anomaly"
    )
    plt.xlabel("feature 1")
    plt.ylabel("feature 2")
    plt.title("Isolation Forest anomaly scores")
    plt.legend(loc="upper left")
    plt.colorbar(plot, label="anomaly score")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "anomaly_scores.svg"))
    plt.close()

    # Second plot: flag rate on the left, tree count on the right.
    rate_percent = []
    for rate in rates:
        rate_percent.append(rate * 100)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(rate_percent, precisions, marker="o", label="precision")
    axes[0].plot(rate_percent, recalls, marker="s", label="recall")
    axes[0].plot(rate_percent, f1_scores, marker="^", label="F1")
    axes[0].axvline(10, color="gray", linestyle="--", label="true rate 10%")
    axes[0].set_xlabel("flag rate (%)")
    axes[0].set_ylabel("score")
    axes[0].set_title("Precision and recall")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(tree_counts, auc_values, marker="o")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("number of trees")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_title("AUC and forest size")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(folder, "threshold_and_trees.svg"))
    plt.close(fig)

    print("\nSaved anomaly_scores.svg and threshold_and_trees.svg")


if __name__ == "__main__":
    main()
