"""Target-wise virtual-screening metrics with label-independent tie handling."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def screening_metrics(labels, scores, fractions=(0.001, 0.005, 0.01, 0.05), alpha=80.5):
    y = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('Expected aligned finite one-dimensional scores and labels')
    if not np.isin(y, [0, 1]).all() or not 0 < y.sum() < len(y):
        raise ValueError('Screening metrics require positive and negative examples')
    if not np.isfinite(alpha) or alpha <= 0 or any(not 0 < f <= 1 for f in fractions):
        raise ValueError('Invalid BEDROC alpha or enrichment fractions')
    y = y.astype(int)
    n, positives = len(y), int(y.sum())
    order = np.argsort(-scores, kind='stable')
    sorted_y, sorted_s = y[order], scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_s)) + 1]
    ends = np.r_[starts[1:], n]
    counts = ends - starts
    hits = np.add.reduceat(sorted_y, starts)
    # Average over random permutations within tied-score blocks. Input files list
    # actives first, so a stable sort alone would yield optimistic enrichment.
    weights = np.exp(-alpha * np.arange(1, n+1) / n)
    observed = float(np.sum(np.add.reduceat(weights, starts) / counts * hits))
    minimum, maximum = weights[-positives:].sum(), weights[:positives].sum()
    result = dict(n=n, actives=positives, inactives=n-positives,
                  prevalence=positives/n, roc_auc=float(roc_auc_score(y, scores)),
                  average_precision=float(average_precision_score(y, scores)),
                  bedroc_80_5=float(np.clip((observed-minimum)/(maximum-minimum), 0., 1.)))
    for fraction in fractions:
        k = max(1, int(n * fraction))
        selected = np.clip(k - starts, 0, counts)
        expected_hits = float(np.sum(hits * selected / counts))
        result[f'ef_{100*fraction:g}pct'] = expected_hits / k / (positives/n)
        result[f'hits_{100*fraction:g}pct'] = expected_hits
    return result
