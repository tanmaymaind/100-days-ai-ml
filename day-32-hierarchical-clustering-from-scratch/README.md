# Day 32: Hierarchical Clustering from Scratch

## Idea
Clustering means putting similar points in the same group, without
giving the model any labels. Hierarchical clustering does it step by
step: start with every point in its own group, then again and again
join the two closest groups. Stop when only the number of groups we
want is left. Here we stop at 3 groups.

## Maths in simple words
The main question is: how far are two groups from each other?
There are three simple ways to answer, called linkage methods:

- Single linkage: distance of the two closest points.
- Complete linkage: distance of the two farthest points.
- Average linkage: average distance of all point pairs.

Point distance is normal Euclidean distance:
sqrt((x1 - x2)^2 + (y1 - y2)^2).

## Data
Fake data with a fixed seed, so the result is the same every run.
90 points in 3 round groups, 30 points each. The group centres are
(0, 0), (4, 4) and (0, 5), and the groups overlap a little, so the
job is not too easy.

## How to run
```
python3 hierarchical_clustering.py
python3 test_hierarchical.py
```
It prints the result for all three linkage methods and saves
`clusters.svg` (true groups, found groups, and merge distance at
every join).

## Results (real measured numbers)
| linkage method | group sizes | accuracy |
|----------------|-------------|----------|
| single | 30, 59, 1 | 0.6778 |
| complete | 30, 31, 29 | 0.9889 |
| average | 30, 32, 28 | 0.9778 |

Accuracy here means: for each found group, count its most common true
label as correct, because group numbers can come in any order.

Single linkage did badly. It only looks at the closest pair, so one
point near another group can pull two full groups together early.
This is called chaining. It joined two real groups into one group of
59 and left 1 point alone. Complete linkage was best here (0.9889,
only 1 point in the wrong group) because it waits until even the
farthest points are close. Average linkage was also good (0.9778).

90 points down to 3 groups means 87 joins. In the plot, the merge
distance stays small for most joins and jumps up at the end. That
jump is a sign that the next join would mix two real groups, so it
also helps in choosing how many groups to keep.

## What I learnt
The linkage method changes the answer a lot. Single linkage can
chain groups together through a few close points. Complete and
average linkage give rounder, safer groups on this kind of data.
Hierarchical clustering also does not need group centres like
K-Means, but it is slow on big data because it checks all group
pairs again and again.
