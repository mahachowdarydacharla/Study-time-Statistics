# Calculation steps

## 1. Study hours and quiz marks
x = [1, 1.5, 2, 2.5, 3, 3.5, 4, 5]

y = [42, 48, 55, 62, 68, 74, 81, 88]

n = 8.

- Sum of x = 22.5. Mean = 22.5 / 8 = **2.8125** hours.
- Median = (2.5 + 3) / 2 = **2.75** hours (middle observations of sorted data).
- Sum of squared deviations from mean = 12.46875.
- Population variance = 12.46875 / 8 = **1.55859375** hours².
- Sample variance = 12.46875 / 7 = **1.78125** hours².
- Population SD = sqrt(1.55859375) = **1.248437** hours.
- Sample SD = sqrt(1.78125) = **1.334635** hours.

## 2. Dot product
Small vectors a = [1, 2, 3] and b = [4, 5, 6].

a · b = 1×4 + 2×5 + 3×6 = **32**.

Paired lists: x · y = 42 + 72 + 110 + 155 + 204 + 259 + 324 + 440 = **1606**.

## 3. Covariance and correlation
Mean y = 518 / 8 = 64.75.

Sum of centered products = sum((x - mean x)(y - mean y)) = 149.125.

Population covariance = 149.125 / 8 = **18.640625** hour-marks.

Sample covariance = 149.125 / 7 = **21.303571** hour-marks.

Population variance of y = 225.1875; sum of its squared deviations = 1801.5.

Pearson r = 149.125 / sqrt(12.46875 × 1801.5) = **0.994997**.

The positive correlation describes the association of these fictional paired values, not a causal effect.

## 4. Outlier and constant vector
Replace the last x value (5) with 25; keep the other seven and all marks unchanged.

New sum = 42.5; new mean = 42.5 / 8 = **5.3125**.

New median = (2.5 + 3) / 2 = **2.75**.

New squared-deviation sum = 449.96875.

New population variance = 449.96875 / 8 = **56.246094**.

New sample variance = 449.96875 / 7 = **64.28125**.

New population SD = **7.499740**; sample SD = **8.017559**.

The mean and variance are sensitive to extreme values. The median is robust here. A value of 25 hours per day is impossible and is used only to demonstrate the effect of an outlier.

For x = [5, 5, 5, 5, 5, 5, 5, 5], mean and median are 5, both variances and SDs are zero. Pearson correlation is undefined; return None instead of dividing by zero.

## 5. Gradient descent
Standardize the study hours: z = (x - 2.8125) / 1.2484365222.

Predict quiz marks: y_hat = w*z + b. Initialize w = b = 0.

Loss: L = mean((y_hat - y)^2).

Gradients: dw = 2*mean((y_hat - y)*z), db = 2*mean(y_hat - y).

Update simultaneously: w = w - learning_rate*dw; b = b - learning_rate*db.

Repeat 100 updates per learning rate. Record initial loss at iteration 0, then loss after each update. Both runs use the same data, initial parameters and loss convention.

| Iteration | Rate 0.01 | Rate 0.1 |
|---:|---:|---:|
| 0 | 4417.750000 | 4417.750000 |
| 1 | 4242.896101 | 2828.169098 |
| 10 | 2950.072166 | 53.154772 |
| 50 | 587.829475 | 2.247495 |
| 100 | 79.907116 | 2.247494 |

Rate 0.1 reduces training loss more quickly for this standardized example. Different data scales and objectives may require different learning rates. The PNG plot uses a log y-axis to show both trajectories clearly.
