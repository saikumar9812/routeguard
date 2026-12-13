import numpy as np
import pytest

from routeguard import evaluate_cascade, fit_threshold, ucb_binomial


def test_ucb_matches_known_values():
    assert ucb_binomial(0, 100, 0.05) == pytest.approx(0.0295, abs=5e-4)
    assert ucb_binomial(5, 100, 0.05) == pytest.approx(0.1023, abs=5e-4)
    assert ucb_binomial(100, 100, 0.05) == 1.0


def _draw(rng, n):
    conf = rng.uniform(0.2, 1.0, n)
    correct = rng.random(n) < conf
    return conf, correct


def _true_risk(t):
    # conf ~ U(0.2, 1), P(wrong | conf) = 1 - conf  =>  P(wrong and conf >= t) = (1 - t)^2 / 1.6
    t = min(max(t, 0.2), 1.0)
    return (1.0 - t) ** 2 / 1.6


def test_guarantee_holds_over_repeated_trials():
    alpha, delta, trials = 0.05, 0.1, 400
    rng = np.random.default_rng(0)
    violations = 0
    for _ in range(trials):
        conf_cal, ok_cal = _draw(rng, 2000)
        violations += _true_risk(fit_threshold(conf_cal, ok_cal, alpha=alpha, delta=delta)) > alpha
    assert violations / trials <= delta


def test_threshold_is_conservative_for_tighter_alpha():
    rng = np.random.default_rng(1)
    conf, ok = _draw(rng, 5000)
    assert fit_threshold(conf, ok, alpha=0.01, delta=0.1) >= fit_threshold(conf, ok, alpha=0.05, delta=0.1)


def test_unreachable_target_defers_everything():
    conf = np.full(50, 0.9)
    ok = np.zeros(50, dtype=bool)
    assert fit_threshold(conf, ok, alpha=0.01, delta=0.1) == np.inf


def test_evaluate_cascade_accounting():
    y = np.array([0, 1, 2, 3])
    small = np.array([0, 1, 9, 9])
    llm = np.array([0, 0, 2, 9])
    conf = np.array([0.9, 0.8, 0.3, 0.2])
    r = evaluate_cascade(conf, small, llm, y, threshold=0.5, cost_small=0.0, cost_llm=1.0)
    assert r["deferral_rate"] == 0.5
    assert r["accuracy"] == 0.75
    assert r["small_error_on_accepted"] == 0.0
    assert r["cost"] == 2.0
