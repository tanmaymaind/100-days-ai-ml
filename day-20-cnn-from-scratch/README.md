# Day 20 — Convolutional Neural Network from Scratch (NumPy only)

**Topic:** Deep learning basics — convolution, max-pooling, backprop through
a CNN, softmax + cross-entropy, mini-batch SGD.

## The idea

Day 9's MLP treats every pixel as an independent input, so it has to
re-learn "this is a circle" separately at every position. A CNN fixes that
with two ideas:

1. **Weight sharing (convolution):** one small 3×3 filter slides over the
   whole image, so the same edge/corner detector fires wherever the pattern
   appears. The network learns *what* to look for, not *where*.
2. **Pooling:** a 2×2 max-pool keeps only the strongest response in each
   little patch, shrinking the image and making the network tolerant to
   small shifts of the shape.

The network built here, all by hand (no sklearn, no PyTorch):

```
16x16 image
  -> Conv(3x3, 8 filters)   14x14x8    (im2col + matrix multiply)
  -> ReLU
  -> MaxPool(2x2)            7x7x8     (argmax routing on the backward pass)
  -> Flatten                 392
  -> Dense(32) -> ReLU
  -> Dense(3) -> softmax + cross-entropy loss
```

Backprop goes through every layer: the dense layers, the ReLU masks, the
max-pool argmax routing (the gradient flows only to the winning pixel of
each 2×2 patch), and the convolution itself (gradients w.r.t. the filters
via `einsum` over the im2col patches, and w.r.t. the input via a
scatter-add "col2im").

## The data

Synthetic, fixed seed (`SEED = 20`): 600 training + 150 test images of
three classes — **circle, square, triangle** — each drawn with random
centre/size jitter and a little Gaussian noise, so the network cannot just
memorise pixel positions.

## How to run

```bash
python3 cnn.py
```

NumPy + matplotlib only. Runs in ~25 s. Outputs `training_curves.svg`
and `samples.svg`.

## Measured results

| Metric | Value |
|---|---|
| Epoch 1 loss | 0.9745 (train acc 0.67, test acc 0.72) |
| Epoch 10 loss | 0.2287 (train acc 0.97, test acc 0.94) |
| Epoch 20 loss | 0.0834 (test acc 1.00) |
| Final loss (epoch 40) | **0.0246** |
| Final train accuracy | **1.0000** (600/600) |
| Final test accuracy | **1.0000** (150/150) |

Confusion matrix on the test set (rows = true, columns = predicted):

| | circle | square | triangle |
|---|---|---|---|
| **circle** | 50 | 0 | 0 |
| **square** | 0 | 50 | 0 |
| **triangle** | 0 | 0 | 50 |

A perfect score is expected here — three clean geometric shapes with
jitter and light noise are an easy problem, and the point of the day was
the CNN machinery, not squeezing accuracy out of a hard dataset. The
learning curve is the honest signal: loss falls from 0.97 to 0.02 and test
accuracy hits 100% by epoch 20, with no overfitting gap (train and test
track each other the whole way).

## Plots

![Training loss and accuracy](training_curves.svg)

![Example shapes](samples.svg)

## What I learned

- A convolution is just a sliding dot product — im2col turns it into one
  matrix multiply, which is why real frameworks do it that way.
- Max-pool's backward pass is almost trivial once you store the argmax:
  the gradient goes to exactly one pixel per 2×2 patch, everything else
  gets zero.
- Weight sharing is the whole point: 8 filters × 9 weights = 72
  parameters do the feature extraction for the entire 16×16 image, where
  an MLP would need a separate weight for every pixel position.
- The network reaches 100% test accuracy by epoch 20 and the loss keeps
  falling after that — the model is still growing more confident, not
  learning anything new.
