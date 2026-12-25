# Small checks for Day 38 LDA code.
# Run: python3 test_lda.py

import numpy as np
from lda import make_data, split_data, train_lda, predict, accuracy


def main():
    data, labels = make_data()
    assert data.shape == (160, 2)
    assert len(labels) == 160

    train_x, train_y, test_x, test_y = split_data(data, labels)
    assert len(train_x) == 120
    assert len(test_x) == 40

    w, threshold, mean0, mean1 = train_lda(train_x, train_y)

    # w is made length 1 in train_lda
    length = np.linalg.norm(w)
    assert abs(length - 1.0) < 0.001

    # class 1 centre should project higher than class 0 centre
    assert mean1.dot(w) > mean0.dot(w)

    guess = predict(test_x, w, threshold)
    assert len(guess) == 40
    score = accuracy(test_y, guess)
    print("test accuracy in check:", round(score, 3))
    assert score > 0.85

    print("all checks passed")


if __name__ == "__main__":
    main()
