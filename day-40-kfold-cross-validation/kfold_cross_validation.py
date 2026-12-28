# Day 40: K-Fold Cross Validation from scratch
# Idea: split the data into 5 parts (folds).
# Train on 4 parts, test on 1 part. Repeat 5 times.
# This gives a better idea of the real accuracy.
# I use a simple KNN model here to test different values of k.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# make simple data: two groups of points
np.random.seed(42)
group0 = np.random.randn(150, 2) + np.array([0, 0])
group1 = np.random.randn(150, 2) + np.array([2.2, 2.2])

X = np.vstack([group0, group1])
y = np.array([0] * 150 + [1] * 150)

# mix the order, otherwise folds will have only one class
order = np.random.permutation(len(X))
X = X[order]
y = y[order]


def knn_predict(train_x, train_y, test_x, k):
    # predict one test point at a time
    result = []
    for point in test_x:
        # distance from this point to every train point
        diff = train_x - point
        distance = np.sqrt(np.sum(diff * diff, axis=1))

        # take the k nearest points
        nearest = np.argsort(distance)[:k]
        votes = train_y[nearest]

        # class with more votes wins
        if np.sum(votes == 1) > np.sum(votes == 0):
            result.append(1)
        else:
            result.append(0)
    return np.array(result)


def make_folds(n, num_folds):
    # return a list of test index lists
    folds = []
    fold_size = n // num_folds
    for i in range(num_folds):
        start = i * fold_size
        end = start + fold_size
        if i == num_folds - 1:
            end = n
        folds.append(list(range(start, end)))
    return folds


def cross_validate(k, num_folds=5):
    folds = make_folds(len(X), num_folds)
    scores = []

    for i in range(num_folds):
        test_index = folds[i]

        # train index = all folds except this one
        train_index = []
        for j in range(num_folds):
            if j != i:
                train_index = train_index + folds[j]

        pred = knn_predict(X[train_index], y[train_index], X[test_index], k)
        correct = np.sum(pred == y[test_index])
        accuracy = correct / len(test_index)
        scores.append(accuracy)

    return scores


# try different values of k
k_values = [1, 3, 5, 9, 15, 25]
all_scores = []
mean_scores = []

print("Data points:", len(X))
print("Folds: 5")
print()

for k in k_values:
    scores = cross_validate(k)
    all_scores.append(scores)
    mean_score = np.mean(scores)
    mean_scores.append(mean_score)
    print("k =", k)
    print("  fold scores:", [round(s, 4) for s in scores])
    print("  mean accuracy:", round(mean_score, 4))
    print("  std:", round(np.std(scores), 4))

best_index = int(np.argmax(mean_scores))
print()
print("Best k:", k_values[best_index])
print("Best mean accuracy:", round(mean_scores[best_index], 4))


# plot 1: mean accuracy for each k
plt.figure(figsize=(7, 5))
plt.plot(k_values, mean_scores, marker="o")
plt.xlabel("k (number of neighbours)")
plt.ylabel("Mean accuracy (5 folds)")
plt.title("K-Fold Cross Validation: accuracy vs k")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("accuracy_vs_k.svg")
plt.close()

# plot 2: score of every fold for each k
plt.figure(figsize=(7, 5))
for i in range(len(k_values)):
    x_points = [k_values[i]] * 5
    plt.scatter(x_points, all_scores[i])
plt.xlabel("k (number of neighbours)")
plt.ylabel("Fold accuracy")
plt.title("Accuracy of each fold")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fold_scores.svg")
plt.close()

print("Saved accuracy_vs_k.svg and fold_scores.svg")
