# Day 37: Perceptron from Scratch
# Idea: a perceptron is the smallest neural network.
# It draws one straight line and puts points on two sides of the line.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# make simple data: two groups of points
np.random.seed(7)
group_a = np.random.randn(60, 2) + np.array([1.2, 1.2])   # label 1
group_b = np.random.randn(60, 2) + np.array([-1.2, -1.2]) # label -1

x = np.vstack([group_a, group_b])
y = np.array([1] * 60 + [-1] * 60)

# shuffle so training sees mixed points
order = np.random.permutation(len(x))
x = x[order]
y = y[order]

# first 90 points for training, last 30 for testing
x_train, y_train = x[:90], y[:90]
x_test, y_test = x[90:], y[90:]

# start with small random weights and bias = 0
weights = np.array([0.1, -0.1])
bias = 0.0
learning_rate = 0.1

def predict_one(point):
    total = weights[0] * point[0] + weights[1] * point[1] + bias
    if total >= 0:
        return 1
    else:
        return -1

# train for 20 rounds (epochs)
mistakes_list = []
for epoch in range(20):
    mistakes = 0
    for i in range(len(x_train)):
        guess = predict_one(x_train[i])
        if guess != y_train[i]:
            mistakes = mistakes + 1
            # move weights towards the correct answer
            weights = weights + learning_rate * y_train[i] * x_train[i]
            bias = bias + learning_rate * y_train[i]
    mistakes_list.append(mistakes)
    print("Epoch", epoch + 1, "mistakes:", mistakes)

# check accuracy on train and test data
def accuracy(points, labels):
    correct = 0
    for i in range(len(points)):
        if predict_one(points[i]) == labels[i]:
            correct = correct + 1
    return correct / len(points)

train_accuracy = accuracy(x_train, y_train)
test_accuracy = accuracy(x_test, y_test)

print()
print("Final weights:", weights)
print("Final bias:", round(bias, 3))
print("Train accuracy:", round(train_accuracy, 3))
print("Test accuracy:", round(test_accuracy, 3))

# plot 1: points and the decision line
plt.figure(figsize=(7, 5))
plt.scatter(x[y == 1][:, 0], x[y == 1][:, 1], label="Class 1")
plt.scatter(x[y == -1][:, 0], x[y == -1][:, 1], label="Class -1")
line_x = np.array([-5, 5])
# line where weights[0]*x + weights[1]*y + bias = 0
line_y = -(weights[0] * line_x + bias) / weights[1]
plt.plot(line_x, line_y, color="black", label="Decision line")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Day 37: Perceptron decision line")
plt.legend()
plt.tight_layout()
plt.savefig("decision_line.svg")
plt.close()

# plot 2: mistakes in each epoch
plt.figure(figsize=(7, 4))
plt.plot(range(1, 21), mistakes_list, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Mistakes in training")
plt.title("Mistakes go down as the perceptron learns")
plt.tight_layout()
plt.savefig("mistakes.svg")
plt.close()

print("Saved plots: decision_line.svg, mistakes.svg")
