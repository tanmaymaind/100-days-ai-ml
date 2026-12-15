# Day 28 - Isolation Forest from Scratch

This project finds anomaly points. An anomaly is a point that is very
different from most other points.

The code uses only NumPy and Matplotlib. There is no scikit-learn model.

## Main idea

Normal points are inside a crowd. If we make random cuts again and again,
a normal point needs many cuts to become alone.

An anomaly is far from the crowd. It can become alone after only a few
cuts.

So the rule is simple:

- small average depth = high anomaly score
- big average depth = low anomaly score

One random tree can give a lucky or unlucky result. This project makes
100 trees and takes the average depth. Many trees together are called a
forest.

## How the code works

1. `make_data` makes two normal groups and some scattered anomalies.
2. `build_tree` chooses x or y randomly and makes a random cut.
3. `make_forest` makes 100 trees. Every tree gets 256 random points.
4. `get_scores` finds the average depth of every test point.
5. The score formula is `2 ** (-average_depth / c(sample_size))`.
6. Labels are used only at the end, to check the result.

A score near 1 means the point became alone very fast. A score near 0.5
means its depth was close to average.

## Data

The seed is fixed at 42, so the result is the same every time.

- Training data: 500 points, with 450 normal points and 50 anomalies
- Test data: 1,000 points, with 900 normal points and 100 anomalies
- Normal points are in two groups
- Anomalies are spread over a bigger square

Some anomalies can fall inside a normal group by chance. Those points are
hard to find because they look normal.

## Run

```bash
python3 isolation_forest.py
python3 test_isolation_forest.py
```

## Results

- ROC-AUC: **0.9429**
- Average normal score: **0.4257**
- Average anomaly score: **0.6052**

ROC-AUC 0.9429 means that in about 94% of pairs, the anomaly got a higher
score than the normal point.

| Flag rate | Precision | Recall | F1 |
|----------:|----------:|-------:|---:|
| 2% | 1.000 | 0.200 | 0.333 |
| 5% | 1.000 | 0.500 | 0.667 |
| 8% | 0.925 | 0.740 | **0.822** |
| 10% | 0.760 | 0.760 | 0.760 |
| 12% | 0.642 | 0.770 | 0.700 |
| 15% | 0.540 | 0.810 | 0.648 |
| 20% | 0.425 | 0.850 | 0.567 |

The best F1 was **0.822 at an 8% flag rate**. The true anomaly rate was
10%, but flagging more points also added more false alarms.

Tree count also mattered, but only up to a point. One tree gave ROC-AUC
0.8723, 10 trees gave 0.9378, and 50 trees gave 0.9475. After that, the
result changed only a little: 100 trees gave 0.9429 and 200 trees gave
0.9410.

![Anomaly scores](anomaly_scores.svg)

![Threshold and forest size](threshold_and_trees.svg)

## Main points

- This model does not measure distance from a centre. It measures how
  fast random cuts can make a point alone.
- The score gives a ranking. A flag rate is still needed to decide which
  points will be called anomalies.
- A high flag rate finds more anomalies, but it also gives more false
  alarms.
