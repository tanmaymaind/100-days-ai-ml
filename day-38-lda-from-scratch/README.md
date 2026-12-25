# Day 38: Linear Discriminant Analysis (LDA) from Scratch

## Idea
LDA is a classification method. It also reduces data
from 2D to 1D. It finds one direction where the two
classes are far from each other, but points inside
each class stay close to their own centre.

Think of two groups of students. LDA finds the one
line on which the two groups look most separate.

## How it works
1. Make 160 points: 80 near (0, 0) for class 0 and
   80 near (2.5, 1.5) for class 1.
2. Use 120 points for training and 40 for testing.
3. Find the mean (centre) of each class.
4. Find the scatter inside each class. Scatter means
   how much points spread around their centre.
5. Best direction:
   `w = inverse(scatter_within) x (mean1 - mean0)`
6. Project every point on w:
   `score = point dot w`
   Now each 2D point becomes one number.
7. Threshold is the middle point between the two
   projected class means. Score above threshold
   means class 1, else class 0.

## How to run
```
python3 lda.py
```
It prints the means, direction, threshold and accuracy.
It also saves `classes_and_direction.svg` and
`projected_scores.svg`.

## Results (measured)
- Class 0 mean: [-0.125, -0.033]
- Class 1 mean: [2.501, 1.597]
- Best direction w: [0.885, 0.466]
- Threshold: 1.415
- Train accuracy: 0.95
- Test accuracy: 0.95

## What I learned
- LDA is not like PCA. PCA only looks at total spread.
  LDA uses the labels, so it looks for separation
  between classes.
- Feature 1 got bigger weight (0.885) than feature 2
  (0.466), because class centres differ more in
  feature 1 (2.5 vs 1.5).
- After projection, two histograms overlap only a
  little. That overlap is why accuracy is 0.95,
  not 1.0.
- LDA works well when both classes have similar
  spread. If spreads are very different, it can fail.
