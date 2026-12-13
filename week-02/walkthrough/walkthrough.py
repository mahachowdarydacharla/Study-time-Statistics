"""Illustrative walkthrough using assignment example; Sheet 3 was not available."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_statistics import X, Y, statistics, pearson, gradient_descent
import numpy as np


def main():
    lines = ['ILLUSTRATIVE WALKTHROUGH (not verified against Sheet 3)',
             f'Input: {X.tolist()}', f'Paired marks: {Y.tolist()}']
    lines.extend(f'{k}: {v:.6f}' for k,v in statistics(X).items())
    lines.extend([f'Dot product: {np.dot(X,Y):.6f}',
                  f'Population covariance: {np.cov(X,Y,ddof=0)[0,1]:.6f}',
                  f'Correlation: {pearson(X,Y):.6f}'])
    losses, _, _ = gradient_descent(X,Y,0.01)
    lines.append(f'Baseline learning rate 0.01: initial loss {losses[0]:.6f}; final loss {losses[-1]:.6f}')
    result = '\n'.join(lines)+'\n'
    print(result,end='')
    Path(__file__).with_name('walkthrough_output.txt').write_text(result,encoding='utf-8')

if __name__ == '__main__':
    main()
