# Day 39: Image Compression with SVD

## What I built

A small program that compresses a grey image with SVD
(Singular Value Decomposition).

The image is 64 x 64 pixels, so it has 4096 numbers.
SVD breaks this table of numbers into simple parts, biggest part first.
If I keep only the first few parts, I store far fewer numbers
and the image still looks close to the original.

The test image is made by hand in code: a gradient background,
a bright circle, a dark square, a rectangle, a soft wave pattern,
and a little noise (seed 42, so the result is the same every run).

## The maths in simple words

SVD writes the image like this:

```text
image = U x S x Vt
```

- `S` holds the singular values. Big values mean important parts.
- Keeping rank `k` means keeping only the first `k` parts.
- Stored numbers for rank `k` = `k x (rows + cols + 1)`.
- Error is mean squared error: the average squared difference
  between the original pixel and the compressed pixel.

## How to run

```bash
python3 svd_image_compression.py
python3 test_svd.py
```

It prints the results and saves two plots:
`compressed_images.svg` and `error_vs_rank.svg`.

## My measured results

| Rank | Error (MSE) | Stored numbers | Storage |
|------|-------------|----------------|---------|
| 1 | 0.022948 | 129 | 3.1% |
| 2 | 0.013388 | 258 | 6.3% |
| 5 | 0.003081 | 645 | 15.7% |
| 10 | 0.000560 | 1290 | 31.5% |
| 20 | 0.000143 | 2580 | 63.0% |
| 40 | 0.000020 | 5160 | 126.0% |

- The first 1 part holds 89.52% of the image energy.
- The first 5 parts hold 98.59% of the energy.
- The first 10 parts hold 99.74% of the energy.

## What I learned

Rank 10 is a good balance here: only 31.5% of the numbers,
but the error is already very small (0.000560).

Rank 40 shows the limit: the error is smallest, but storage is
126.0%, which is more than the full image. That is not compression.
So a bigger rank is not always better. We have to pick a rank
where the image looks good and the storage is really smaller.
