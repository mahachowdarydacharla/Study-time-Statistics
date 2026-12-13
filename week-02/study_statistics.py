"""Week 2: independent study-time statistics task."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
X = np.array([1., 1.5, 2., 2.5, 3., 3.5, 4., 5.])
Y = np.array([42., 48., 55., 62., 68., 74., 81., 88.])


def statistics(x):
    return dict(mean=np.mean(x), median=np.median(x),
                population_variance=np.var(x, ddof=0),
                sample_variance=np.var(x, ddof=1),
                population_sd=np.std(x, ddof=0), sample_sd=np.std(x, ddof=1))


def pearson(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError('Paired vectors must have equal length >= 2.')
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def gradient_descent(x, y, rate, iterations=100):
    """Batch GD for linear regression with standardized x and full MSE."""
    scale = np.std(x, ddof=0)
    if scale == 0:
        raise ValueError('Cannot standardize a constant feature.')
    z = (x - np.mean(x)) / scale
    w = b = 0.0
    losses = []
    for i in range(iterations + 1):
        error = w * z + b - y
        losses.append(float(np.mean(error ** 2)))
        if i < iterations:
            dw = 2 * np.mean(error * z)
            db = 2 * np.mean(error)
            w -= rate * dw
            b -= rate * db
    return np.array(losses), w / scale, b - w * np.mean(x) / scale


def main():
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    lines = []
    def log(s=''):
        print(s)
        lines.append(str(s))
    log('STUDY-TIME STATISTICS | INDEPENDENT TASK')
    log(f'Study hours: {X.tolist()}\nQuiz marks: {Y.tolist()}')
    log('\n1. Descriptive statistics (study hours)')
    for k, v in statistics(X).items():
        log(f'{k}: {v:.6f}')
    log(f'\nPaired dot product: {np.dot(X,Y):.6f}')
    log(f'Small-vector dot product [1, 2, 3] . [4, 5, 6]: {np.dot([1,2,3],[4,5,6])}')
    log(f'Population covariance: {np.cov(X,Y,ddof=0)[0,1]:.6f}')
    log(f'Sample covariance: {np.cov(X,Y,ddof=1)[0,1]:.6f}')
    log(f'Pearson correlation: {pearson(X,Y):.6f}')
    log('Positive association; not evidence of causation.')
    outlier = X.copy(); outlier[-1] = 25.
    log('\n2. Outlier test (5 -> 25 hours)')
    for k, v in statistics(outlier).items():
        log(f'{k}: {v:.6f}')
    log(f'Outlier correlation (marks unchanged): {pearson(outlier,Y):.6f}')
    log('Mean and variance increase; median remains unchanged. 25 hours/day is deliberately unrealistic.')
    constant = np.full(8, 5.)
    log('\n3. Constant-vector test')
    for k, v in statistics(constant).items():
        log(f'{k}: {v:.6f}')
    r = pearson(constant,Y)
    log('Correlation: undefined (zero standard deviation); division skipped.' if r is None else str(r))
    log('\n4. Gradient descent (100 updates, standardized study hours, MSE)')
    histories = {}
    for rate in (0.01, 0.1):
        losses, slope, intercept = gradient_descent(X,Y,rate)
        histories[rate] = losses
        log(f'Learning rate: {rate}')
        for step in (0, 1, 10, 50, 100):
            log(f'  Iteration {step}: loss={losses[step]:.6f}')
        log(f'  Raw-hours model: marks = {slope:.6f} * hours + {intercept:.6f}')
    log('Observation: 0.1 converges faster than 0.01 for this standardized problem.')
    log('\n5. Automated checks')
    checks = {
        'eight paired observations': len(X) == len(Y) == 8,
        'mean': np.isclose(np.mean(X), 2.8125),
        'median': np.isclose(np.median(X), 2.75),
        'variance conventions': np.isclose(np.var(X,ddof=1),np.var(X)*8/7),
        'dot product': np.dot(X,Y)==1606,
        'covariance and correlation': np.isclose(np.cov(X,Y,ddof=0)[0,1],18.640625) and np.isclose(pearson(X,Y),0.99499721),
        'outlier raises variance but not median': np.var(outlier)>np.var(X) and np.median(outlier)==np.median(X),
        'constant vector handled': r is None and np.std(constant)==0,
        'loss decreases for both rates': all(np.all(np.diff(h)<=1e-9) for h in histories.values()),
        'faster rate lower final loss': histories[0.1][-1]<histories[0.01][-1],
    }
    for name, passed in checks.items():
        log(f'{"PASS" if passed else "FAIL"}: {name}')
    assert all(checks.values()), 'One or more tests failed.'
    with (out/'loss_history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['iteration','loss_lr_0.01','loss_lr_0.1'])
        writer.writerows(zip(range(101), histories[0.01], histories[0.1]))
    with (out/'study_data.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['day','study_hours','quiz_marks'])
        writer.writerows(zip(range(1,9),X,Y))
    fig, ax = plt.subplots(figsize=(8,4.8))
    for rate, losses in histories.items():
        ax.plot(range(101), losses, label=f'Learning rate {rate}', linewidth=2)
    ax.set(xlabel='Iteration (number of updates)', ylabel='Mean squared error (log scale)', title='Gradient descent: loss against iteration', yscale='log')
    ax.grid(True, alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out/'loss_plot.png', dpi=160); plt.close(fig)
    log('\nSaved study_data.csv, loss_history.csv and loss_plot.png.')
    (out/'actual_output.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__ == '__main__':
    main()
