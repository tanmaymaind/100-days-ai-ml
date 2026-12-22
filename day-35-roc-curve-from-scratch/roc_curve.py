# Day 35: ROC curve and AUC from scratch
# A model gives a score between 0 and 1 for every person.
# We check many cut-off values (thresholds) and see the trade-off.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_data():
    # Fixed seed, so the result is same every time we run.
    np.random.seed(35)

    # 100 people who are actually positive (label 1)
    # Their scores are mostly high.
    positive_scores = np.random.normal(0.72, 0.16, 100)

    # 100 people who are actually negative (label 0)
    # Their scores are mostly low.
    negative_scores = np.random.normal(0.35, 0.16, 100)

    scores = np.concatenate([positive_scores, negative_scores])
    labels = np.array([1] * 100 + [0] * 100)

    # Keep every score between 0 and 1.
    scores = np.clip(scores, 0, 1)
    return labels, scores


def rates_at_threshold(labels, scores, threshold):
    # Score >= threshold means we predict positive.
    tp = 0  # true positive: said yes, actually yes
    fp = 0  # false positive: said yes, actually no
    tn = 0  # true negative: said no, actually no
    fn = 0  # false negative: said no, actually yes

    for i in range(len(labels)):
        if scores[i] >= threshold and labels[i] == 1:
            tp = tp + 1
        elif scores[i] >= threshold and labels[i] == 0:
            fp = fp + 1
        elif scores[i] < threshold and labels[i] == 0:
            tn = tn + 1
        else:
            fn = fn + 1

    tpr = tp / (tp + fn)  # how many real positives we caught
    fpr = fp / (fp + tn)  # how many real negatives we wrongly flagged
    return tp, fp, tn, fn, tpr, fpr


def roc_points(labels, scores):
    # Try every different score as a threshold, from high to low.
    thresholds = sorted(set(scores), reverse=True)
    thresholds = [1.01] + thresholds + [0.0]

    fpr_list = []
    tpr_list = []
    for threshold in thresholds:
        tp, fp, tn, fn, tpr, fpr = rates_at_threshold(labels, scores, threshold)
        fpr_list.append(fpr)
        tpr_list.append(tpr)
    return thresholds, fpr_list, tpr_list


def auc_score(fpr_list, tpr_list):
    # AUC = area under the ROC curve.
    # We add small trapezoid areas one by one.
    total = 0.0
    for i in range(1, len(fpr_list)):
        width = fpr_list[i] - fpr_list[i - 1]
        avg_height = (tpr_list[i] + tpr_list[i - 1]) / 2
        total = total + width * avg_height
    return total


def main():
    labels, scores = make_data()
    thresholds, fpr_list, tpr_list = roc_points(labels, scores)
    auc = auc_score(fpr_list, tpr_list)

    # Result at the common threshold 0.5
    tp, fp, tn, fn, tpr, fpr = rates_at_threshold(labels, scores, 0.5)
    accuracy = (tp + tn) / len(labels)
    precision = tp / (tp + fp)
    recall = tpr

    # Best threshold by Youden's J = TPR - FPR (simple rule)
    best_j = -1
    best_threshold = 0.5
    best_tpr = 0
    best_fpr = 0
    for i in range(len(thresholds)):
        j = tpr_list[i] - fpr_list[i]
        if j > best_j:
            best_j = j
            best_threshold = thresholds[i]
            best_tpr = tpr_list[i]
            best_fpr = fpr_list[i]

    print("Total samples:", len(labels))
    print("AUC:", round(auc, 4))
    print()
    print("At threshold 0.5:")
    print("TP:", tp, "FP:", fp, "TN:", tn, "FN:", fn)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall (TPR):", round(recall, 4))
    print("FPR:", round(fpr, 4))
    print()
    print("Best threshold (Youden J):", round(float(best_threshold), 4))
    print("Best TPR:", round(best_tpr, 4), "Best FPR:", round(best_fpr, 4))

    # Plot the ROC curve
    plt.figure(figsize=(6, 5))
    plt.plot(fpr_list, tpr_list, color="darkorange", linewidth=2,
             label="ROC curve (AUC = " + str(round(auc, 3)) + ")")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--",
             label="Random guess (AUC = 0.5)")
    plt.scatter([fpr], [tpr], color="red", zorder=5, label="Threshold 0.5")
    plt.scatter([best_fpr], [best_tpr], color="green", zorder=5,
                label="Best threshold")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR / Recall)")
    plt.title("Day 35: ROC Curve from Scratch")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curve.svg")
    print()
    print("Saved plot: roc_curve.svg")


if __name__ == "__main__":
    main()
