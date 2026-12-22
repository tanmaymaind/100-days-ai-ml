# Day 35: ROC Curve and AUC from Scratch

## Idea
A classification model often gives a score between 0 and 1, not just yes or no.
We pick a cut-off value, called a threshold. Score above the threshold means "yes".

If the threshold is very low, we catch almost every real positive case,
but we also flag many negative cases by mistake.
If the threshold is very high, we flag very few wrong cases,
but we also miss many real positive cases.

The ROC curve shows this trade-off for every possible threshold.
AUC is the area under that curve. It is one number for the full model:
- AUC = 1.0 means perfect separation
- AUC = 0.5 means no better than a random guess

## Simple maths
- TPR (True Positive Rate / Recall) = TP / (TP + FN)
- FPR (False Positive Rate) = FP / (FP + TN)
- AUC = area under the ROC curve, added up in small trapezoid pieces

## How to run
```
python3 roc_curve.py
```
Only numpy and matplotlib are needed. The data is synthetic (made in code)
with a fixed seed, so the result is the same every run.

## My results
- Total samples: 200 (100 positive, 100 negative)
- AUC: 0.9364

At threshold 0.5:
- TP: 91, FP: 22, TN: 78, FN: 9
- Accuracy: 0.845
- Precision: 0.8053
- Recall (TPR): 0.91
- FPR: 0.22

Best threshold by Youden's J (TPR - FPR): 0.5721
- TPR there: 0.83, FPR there: 0.08

## What I learned
Accuracy at one threshold does not tell the full story.
At 0.5, recall was high (0.91) but 22 negative cases were wrongly flagged.
At 0.5721, fewer wrong flags (FPR 0.08), but recall dropped to 0.83.
The right threshold depends on which mistake costs more.
AUC (0.9364 here) checks the model at all thresholds together.

![ROC curve](roc_curve.svg)
