from __future__ import annotations

import numpy as np
from scipy.stats import beta


def ucb_binomial(errors: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate, valid with probability >= 1 - delta."""
    if errors >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, errors + 1, n - errors))


def fit_threshold(confidence, correct, alpha: float, delta: float) -> float:
    confidence = np.asarray(confidence, dtype=float)
    wrong = ~np.asarray(correct, dtype=bool)
    n = len(confidence)
    candidates = np.unique(confidence)[::-1]
    chosen = np.inf
    for t in candidates:
        risk_errors = int(np.sum(wrong & (confidence >= t)))
        if ucb_binomial(risk_errors, n, delta) > alpha:
            break
        chosen = float(t)
    return chosen
