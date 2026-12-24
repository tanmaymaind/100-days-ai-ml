# Small checks for Day 37
# Run: python3 test_perceptron.py

weights = [0.37, 0.07]
bias = 0.1

def predict_one(point):
    total = weights[0] * point[0] + weights[1] * point[1] + bias
    if total >= 0:
        return 1
    else:
        return -1

# point near class 1 centre should be 1
assert predict_one([1.2, 1.2]) == 1
# point near class -1 centre should be -1
assert predict_one([-1.2, -1.2]) == -1
# far positive point should be 1
assert predict_one([5, 5]) == 1

print("All checks passed")
