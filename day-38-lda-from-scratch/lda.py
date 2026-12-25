# Day 38: Linear Discriminant Analysis (LDA) from scratch
# LDA finds one direction where two classes are far apart
# but points inside each class stay close together.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_data():
    # fixed seed, so results are same every run
    np.random.seed(42)

    # class 0: centre (0, 0), class 1: centre (2.5, 1.5)
    class0 = np.random.randn(80, 2) * 1.0 + [0.0, 0.0]
    class1 = np.random.randn(80, 2) * 1.0 + [2.5, 1.5]

    data = np.vstack([class0, class1])
    labels = np.array([0] * 80 + [1] * 80)
    return data, labels


def split_data(data, labels):
    # simple split: first 60 of each class train, rest test
    train_x = np.vstack([data[0:60], data[80:140]])
    train_y = np.array([0] * 60 + [1] * 60)
    test_x = np.vstack([data[60:80], data[140:160]])
    test_y = np.array([0] * 20 + [1] * 20)
    return train_x, train_y, test_x, test_y


def train_lda(data, labels):
    class0 = data[labels == 0]
    class1 = data[labels == 1]

    # step 1: mean (centre) of each class
    mean0 = class0.mean(axis=0)
    mean1 = class1.mean(axis=0)

    # step 2: scatter inside each class
    # scatter tells how much points spread around their mean
    scatter0 = np.cov(class0.T) * (len(class0) - 1)
    scatter1 = np.cov(class1.T) * (len(class1) - 1)
    scatter_within = scatter0 + scatter1

    # step 3: best direction w
    # w = inverse(scatter_within) x (mean1 - mean0)
    w = np.linalg.inv(scatter_within).dot(mean1 - mean0)

    # make w length 1, so numbers stay simple to read
    w = w / np.linalg.norm(w)

    # step 4: project class means on w, threshold is middle point
    middle0 = mean0.dot(w)
    middle1 = mean1.dot(w)
    threshold = (middle0 + middle1) / 2
    return w, threshold, mean0, mean1


def predict(data, w, threshold):
    # project each point on w, then compare with threshold
    scores = data.dot(w)
    result = []
    for score in scores:
        if score > threshold:
            result.append(1)
        else:
            result.append(0)
    return np.array(result)


def accuracy(true_labels, guessed_labels):
    correct = 0
    for i in range(len(true_labels)):
        if true_labels[i] == guessed_labels[i]:
            correct = correct + 1
    return correct / len(true_labels)


def save_plots(data, labels, w, threshold):
    # plot 1: original points and LDA direction line
    plt.figure(figsize=(6, 5))
    plt.scatter(data[labels == 0, 0], data[labels == 0, 1],
                color="steelblue", label="class 0")
    plt.scatter(data[labels == 1, 0], data[labels == 1, 1],
                color="tomato", label="class 1")
    # direction line through the middle of the two centres
    centre = np.array([1.25, 0.75])
    line_start = centre - 3 * w
    line_end = centre + 3 * w
    plt.plot([line_start[0], line_end[0]],
             [line_start[1], line_end[1]],
             color="black", linewidth=2, label="LDA direction")
    plt.xlabel("feature 1")
    plt.ylabel("feature 2")
    plt.title("Two classes and the LDA direction")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("classes_and_direction.svg")
    plt.close()

    # plot 2: points projected on one line (1D scores)
    scores = data.dot(w)
    plt.figure(figsize=(6, 4))
    plt.hist(scores[labels == 0], bins=15, alpha=0.6,
             color="steelblue", label="class 0")
    plt.hist(scores[labels == 1], bins=15, alpha=0.6,
             color="tomato", label="class 1")
    plt.axvline(threshold, color="black", linewidth=2,
                label="threshold")
    plt.xlabel("projected score (data dot w)")
    plt.ylabel("number of points")
    plt.title("After LDA: 2D data becomes 1D scores")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("projected_scores.svg")
    plt.close()


def main():
    data, labels = make_data()
    train_x, train_y, test_x, test_y = split_data(data, labels)

    w, threshold, mean0, mean1 = train_lda(train_x, train_y)

    train_guess = predict(train_x, w, threshold)
    test_guess = predict(test_x, w, threshold)

    print("class 0 mean:", np.round(mean0, 3))
    print("class 1 mean:", np.round(mean1, 3))
    print("best direction w:", np.round(w, 3))
    print("threshold:", round(float(threshold), 3))
    print("train accuracy:", round(accuracy(train_y, train_guess), 3))
    print("test accuracy:", round(accuracy(test_y, test_guess), 3))

    save_plots(data, labels, w, threshold)
    print("saved classes_and_direction.svg and projected_scores.svg")


if __name__ == "__main__":
    main()
