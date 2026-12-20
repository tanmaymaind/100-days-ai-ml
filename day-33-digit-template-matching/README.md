# Day 33: Digit Recognition with Template Matching

## Idea
Template matching is one of the simplest computer vision ideas.
We keep one clean picture of every digit, 0 to 9. These clean
pictures are called templates. When a new digit picture comes,
we compare it with all 10 templates and pick the template that
looks most similar. That template's digit is our answer.

## Maths in simple words
Every digit here is a small picture of 7 rows and 5 columns,
so 35 pixels in total. A pixel is 1 if it is filled and 0 if
it is empty.

To compare two pictures, we count how many pixels are
different. This count is called the Hamming distance.

difference = number of pixels where picture != template

Small difference means the pictures look alike. So we simply
choose the digit with the smallest difference. No training
is needed, because the templates are made by hand.

## Data
The 10 templates are written by hand in the code as text,
like "01110" for one row of the digit 0.

Test pictures are made by adding noise to the templates.
Noise means flipping pixels at random: a filled pixel
becomes empty, or an empty pixel becomes filled. This is
like dust on a scanned page or messy handwriting. We test
200 noisy pictures per digit at each noise level, with a
fixed random seed (42), so the result is the same every run.

## How to run
```
python3 digit_template_matching.py
python3 test_digit_template_matching.py
```
It prints the accuracy at every noise level and saves
`accuracy.svg` (the accuracy curve and a few noisy example
digits with their true and guessed labels).

## Results (real measured numbers)
| noise level | accuracy |
|-------------|----------|
| 0.00 | 1.0000 |
| 0.05 | 0.9995 |
| 0.10 | 0.9960 |
| 0.15 | 0.9720 |
| 0.20 | 0.9310 |
| 0.25 | 0.8400 |
| 0.30 | 0.7085 |

With no noise, accuracy is perfect, because every test
picture is exactly its own template. Even at 10% noise
(about 3-4 wrong pixels out of 35), accuracy is still
0.9960. After that it falls faster: at 30% noise (about
10 wrong pixels), only 0.7085 of pictures are read
correctly. The reason is simple - with too many flipped
pixels, a noisy 8 can start looking more like a 9 or a 0
than like an 8.

## What I learned
- Template matching needs no training, only good templates.
- It works well when pictures look like the templates and
  noise is small.
- Its big weakness: if the digit is shifted, bigger, or
  written in a very different style, the pixel-by-pixel
  comparison breaks. Real systems first fix the position
  and size, or use a model that learns features, like a CNN.
