# Day 29 - Polynomial Regression and Overfitting

This project fits curves to data and shows overfitting in a simple way.

Overfitting means the model memorises the training points, including the
random noise. It looks very good on training data but does badly on new data.

The code uses only NumPy and Matplotlib. There is no scikit-learn model.

## Main idea

A polynomial curve looks like this:

```text
y = w0 + w1*x + w2*x^2 + w3*x^3 + ...
```

The degree is the highest power of x. Degree 1 is a straight line.
Degree 3 can bend more. Degree 15 can bend a lot.

- Small degree: the curve is too simple and misses the real pattern.
  This is called underfitting.
- Middle degree: the curve follows the real pattern well.
- Big degree: the curve chases every training point and its noise.
  This is overfitting.

So we should not pick the model with the smallest training error.
We pick it with test error, using data the model never saw in training.

## How the code works

1. `make_data` makes data from `sin(2*pi*x)` plus small random noise.
   Training data has only 30 points. Test data has 200 points.
2. `make_features` turns x into columns like `[1, x, x^2, x^3]`.
3. `fit_model` uses least squares (`np.linalg.lstsq`) to find the weights.
4. The main loop tries every degree from 1 to 15.
5. For each degree it prints train MSE and test MSE.
   MSE means mean squared error, the average of squared mistakes.
   Smaller MSE is better.

## Data

The seed is fixed at 42, so the result is the same every time.

- True pattern: `y = sin(2*pi*x)`, where x is between 0 and 1
- Noise: normal noise with standard deviation 0.15
- Training points: 30
- Test points: 200

## Run

```bash
python3 polynomial_regression.py
python3 test_polynomial_regression.py
```

## Results

| Degree | Train MSE | Test MSE |
|--------|-----------|----------|
| 1 | 0.2251 | 0.2091 |
| 3 | 0.0176 | 0.0295 |
| 5 | 0.0158 | **0.0249** |
| 10 | 0.0136 | 0.0300 |
| 15 | **0.0100** | 0.6219 |

- Best degree by test error: **5**, with test MSE **0.0249**.
- Degree 1 is too simple. Its test MSE is 0.2091.
- Degree 15 has the smallest train MSE, 0.0100, but the worst test
  MSE, 0.6219. That gap is overfitting.
- Train error keeps going down as degree grows. Test error goes down
  first, then up. That U-shape is the main lesson of this project.

## Plots

- `fit_curves.svg` - fitted curves for degree 1, 3, 5 and 15, with the
  training points and the true curve.
- `error_vs_degree.svg` - train MSE and test MSE for degrees 1 to 15.

## One thing I learned

A more flexible model is not always a better model. Training error alone
can fool us, because a big model can memorise noise. Test data, which the
model has not seen, gives the honest answer.
