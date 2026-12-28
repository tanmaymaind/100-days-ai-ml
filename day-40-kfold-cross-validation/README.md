# Day 40: K-Fold Cross Validation from Scratch

## What I built

A small program that checks a model with K-Fold Cross Validation.

One train-test split can give a lucky or unlucky score.
So I split the data into 5 parts, called folds.
I train on 4 parts and test on 1 part.
Then I repeat this 5 times, so every part becomes the test part once.
The average of the 5 scores is a safer accuracy.

The model I test here is simple KNN (K-Nearest Neighbours).
I try different values of k and pick the best one.

The data is made in code: 300 points, 150 from each class,
2 features per point, seed 42, so the result is the same every run.

## The idea in simple words

```text
300 points -> 5 folds of 60 points each

Round 1: test fold 1, train on folds 2, 3, 4, 5
Round 2: test fold 2, train on folds 1, 3, 4, 5
... and so on for 5 rounds

mean accuracy = average of the 5 fold scores
```

- k means: how many nearest neighbours vote for the class.
- Small k can follow noise. Big k can become too smooth.
- Std (standard deviation) shows how much the 5 scores change.
  Small std means the score is stable.

## How to run

```bash
python3 kfold_cross_validation.py
python3 test_kfold.py
```

It prints the results and saves two plots:
`accuracy_vs_k.svg` and `fold_scores.svg`.

## My measured results

| k | Fold scores | Mean accuracy | Std |
|---|-------------|---------------|-----|
| 1 | 0.9000, 0.9667, 0.9000, 0.9167, 0.9500 | 0.9267 | 0.0271 |
| 3 | 0.9167, 0.9667, 0.9167, 0.9500, 0.9333 | 0.9367 | 0.0194 |
| 5 | 0.9167, 0.9667, 0.9167, 0.9500, 0.9500 | 0.9400 | 0.0200 |
| 9 | 0.9167, 0.9500, 0.9000, 0.9500, 0.9500 | 0.9333 | 0.0211 |
| 15 | 0.9167, 0.9500, 0.9000, 0.9333, 0.9333 | 0.9267 | 0.0170 |
| 25 | 0.9167, 0.9500, 0.8667, 0.9333, 0.9500 | 0.9233 | 0.0309 |

Best k is 5, with mean accuracy 0.9400 (94%).

## What I learned

The fold scores change from fold to fold.
For k = 5, one fold gives 0.9167 and another gives 0.9667.
If I used only one split, I could report the lucky score
and think the model is better than it really is.

Cross validation tests every point once, so the mean score
is more honest. It also helped me pick k = 5 in a fair way,
instead of guessing.
