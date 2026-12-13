# Week 02 — Study-Time Statistics and Gradient Descent

## Objective
Calculate descriptive statistics and paired-vector operations, test an outlier and a constant vector, and compare batch gradient descent at learning rates 0.01 and 0.1.

## Data provenance
Eight synthetic daily study-hour and quiz-mark pairs supplied as a concrete example in the assignment prompt. No real student data, external dataset, or credentials are used. The 25-hour value is a deliberately unrealistic stress test, not a genuine observation.

## Setup and execution (Windows / VS Code)
1. Extract the ZIP and open the `week-02` folder in VS Code.
2. Install Python 3 and the Python extension for VS Code if needed.
3. Open Terminal > New Terminal and run:

```bash
python -m pip install -r requirements.txt
python walkthrough/walkthrough.py
python study_statistics.py
```

If your Windows installation uses `py` instead of `python`, substitute `py` in these commands. Tested with NumPy 2.3.5 and Matplotlib 3.10.8. The script saves files without needing a graphical display.

## Project structure
- `study_statistics.py` — independent task, tests, and plot generation
- `walkthrough/walkthrough.py` — illustrative baseline walkthrough at learning rate 0.01
- `walkthrough/walkthrough_output.txt` — actual baseline output
- `calculations.md` — calculation steps and gradient descent method
- `requirements.txt` — dependencies
- `outputs/study_data.csv` — eight input pairs
- `outputs/actual_output.txt` — actual results and nine passing automated checks
- `outputs/loss_history.csv` — losses for iterations 0–100 for both learning rates
- `outputs/loss_plot.png` — labelled loss plot (logarithmic y-axis)

## Observations
1. Study hours have mean 2.8125, median 2.75 and population variance 1.558594. Replacing 5 with 25 increases the mean to 5.3125 and population variance to 56.246094. The median is unchanged because the middle two sorted observations do not change.
2. Pearson correlation is 0.994997 in the original synthetic sample, indicating strong positive linear association, not causation. Keeping marks unchanged while introducing the outlier decreases the correlation to 0.682101. A constant vector has zero standard deviation; correlation is undefined and the code explicitly skips division by zero.
3. For the same standardized feature, initial parameters, full mean squared error and 100 updates, learning rate 0.01 reaches loss 79.907116, whereas 0.1 reaches 2.247494. The larger rate converges faster in this specific experiment. It is not universally better.

## Conventions and limitations
- Population variance, standard deviation and covariance: divide by n (NumPy `ddof=0`). Sample statistics: divide by n−1 (`ddof=1`).
- Linear regression includes an intercept and uses study hours standardized using population SD. This chosen configuration keeps the learning-rate comparison stable; both rates use identical inputs and zero initialization. Loss is measured before training and after each update.
- These are eight fictional observations, with no independent test set. Training loss is not a measure of generalization. No causal conclusions are justified.
- **Sheet 3 limitation:** the original Hands-On Code Walkthrough was not provided or found in the available files. The separate walkthrough is an illustrative baseline using the assignment's supplied example and is not a verified reproduction of Sheet 3. Replace it with the exact Sheet 3 inputs/code once available. The independent task adds learning rate 0.1, outlier and constant-vector tests, plot and checks. Any additional Sheet 5 criteria not included in the prompt remain unverified.

## Submission
After reviewing and running the scripts yourself, upload the entire folder to a GitHub repository or supported project-sharing service. Verify the evaluator can open the link (for example, use a public GitHub repository with no sensitive data). Submit the actual repository or folder URL. No external repository has been created by this package.
