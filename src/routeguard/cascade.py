from __future__ import annotations

import numpy as np


def evaluate_cascade(confidence, small_pred, llm_pred, y, threshold: float, cost_small: float, cost_llm: float) -> dict:
    confidence, small_pred, llm_pred, y = map(np.asarray, (confidence, small_pred, llm_pred, y))
    accepted = confidence >= threshold
    final = np.where(accepted, small_pred, llm_pred)
    n = len(y)
    return {
        "threshold": float(threshold),
        "deferral_rate": float(np.mean(~accepted)),
        "accuracy": float(np.mean(final == y)),
        "small_only_accuracy": float(np.mean(small_pred == y)),
        "llm_only_accuracy": float(np.mean(llm_pred == y)),
        "small_error_on_accepted": float(np.mean(accepted & (small_pred != y))),
        "cost": float(n * cost_small + np.sum(~accepted) * cost_llm),
        "llm_only_cost": float(n * cost_llm),
    }
