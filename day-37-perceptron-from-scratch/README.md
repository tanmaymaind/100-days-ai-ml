# Day 37: Perceptron from Scratch

## Idea
A perceptron is the smallest neural network.
It draws one straight line. Points on one side are class 1,
points on the other side are class -1.

## How it works
1. Make 120 points: 60 near (1.2, 1.2) with label 1,
   and 60 near (-1.2, -1.2) with label -1.
2. Start with small weights [0.1, -0.1] and bias 0.
3. For each point, calculate
   `total = w1 * x1 + w2 * x2 + bias`.
   If total >= 0, guess 1. Else guess -1.
4. If the guess is wrong, change the weights:
   `weights = weights + 0.1 * true_label * point`.
   This moves the line in the correct direction.
5. Repeat for 20 rounds (epochs).

## How to run
```
python3 perceptron.py
```
It prints mistakes in each epoch and saves
`decision_line.svg` and `mistakes.svg`.

## Results (measured)
- Training points: 90, test points: 30
- Epoch 1 mistakes: 6
- Mistakes stayed between 2 and 6 in later epochs.
  They never became 0.
- Final weights: [0.370, 0.073], bias: 0.1
- Train accuracy: 0.956
- Test accuracy: 0.967

## What I learned
- The two groups overlap a little, so no single straight
  line can separate all points. That is why mistakes
  never became 0, but accuracy is still high.
- A perceptron works perfectly only when data can be
  separated by a straight line. This is called
  "linearly separable" data.
- This small idea is the base of bigger neural networks.
  Day 9 MLP used many such units together.
