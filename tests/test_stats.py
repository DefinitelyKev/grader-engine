from __future__ import annotations

import math

import numpy as np
import pytest

from grader_engine.stats import (
    Logistic,
    benjamini_hochberg,
    cohen_kappa,
    difference,
    heterogeneity,
    kish_ess,
    kmeans,
    korn_graubard,
    labels_only,
    mcnemar_exact,
    rectified_mean,
    silhouette,
    trials_to_detect_drop,
    wilson,
)
from grader_engine.types import Estimate


def _population(rng: np.random.Generator, n: int, p: float, judge_err: float):
    y = (rng.random(n) < p).astype(float)
    flip = rng.random(n) < judge_err
    h = np.where(flip, 1 - y, y) * 0.8 + 0.1
    return y, h


def test_wilson_contains_point_and_shrinks_with_n():
    lo1, hi1 = wilson(0.3, 20)
    lo2, hi2 = wilson(0.3, 200)
    assert lo1 < 0.3 < hi1
    assert hi2 - lo2 < hi1 - lo1
    assert wilson(0.0, 10)[0] == 0.0


def test_korn_graubard_widens_small_samples():
    assert korn_graubard(30, 4) < 30
    assert korn_graubard(30, 1000) == pytest.approx(30, rel=0.01)


def test_rectified_mean_covers_truth_with_uniform_labels():
    rng = np.random.default_rng(1)
    hits, widths, lo_widths = 0, [], []
    reps, p = 400, 0.6
    for _ in range(reps):
        y, h = _population(rng, 200, p, 0.15)
        lab = rng.choice(200, 30, replace=False)
        yy = np.full(200, np.nan)
        yy[lab] = y[lab]
        pi = np.full(200, 30 / 200)
        est = rectified_mean(h, yy, pi)
        hits += est.ci_low <= p <= est.ci_high
        widths.append(est.half_width)
        lo_widths.append(labels_only(yy, pi).half_width)
    assert 0.92 <= hits / reps <= 0.985
    assert np.mean(widths) < np.mean(lo_widths)


def test_rectified_mean_is_unbiased_under_unequal_probabilities():
    rng = np.random.default_rng(2)
    p, errs = 0.4, []
    for _ in range(600):
        y, h = _population(rng, 300, p, 0.25)
        pi = np.clip(0.05 + 0.3 * (np.abs(h - 0.5) < 0.3), 0.05, 1.0)
        chosen = rng.random(300) < pi
        yy = np.where(chosen, y, np.nan)
        errs.append(rectified_mean(h, yy, pi).value - y.mean())
    assert abs(np.mean(errs)) < 0.01


def test_certain_labels_add_no_variance():
    h = np.full(10, 0.5)
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    est = rectified_mean(h, y, np.ones(10), superpopulation=False)
    assert est.value == pytest.approx(0.5)
    assert est.variance == pytest.approx(0.0)


def test_rectified_mean_without_labels_is_judge_only():
    est = rectified_mean(np.array([0.2, 0.8, 1.0]), np.full(3, np.nan), np.full(3, np.nan))
    assert est.method == "judge-only"
    assert math.isnan(est.ci_low)
    assert est.value == pytest.approx(2 / 3)


def test_rectified_mean_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        rectified_mean(np.array([0.5, 0.5]), np.array([1.0, np.nan]), np.array([0.0, 0.5]))
    with pytest.raises(ValueError):
        rectified_mean(np.array([]), np.array([]), np.array([]))


def test_difference_and_bh():
    a = Estimate(0.5, 0.4, 0.6, 100, 30, 100, "ppi", 1.0, 0.0025)
    b = Estimate(0.7, 0.6, 0.8, 100, 30, 100, "ppi", 1.0, 0.0025)
    d = difference(a, b)
    assert d.diff == pytest.approx(0.2)
    assert d.ci_low > 0 and d.p_value < 0.01
    assert benjamini_hochberg([0.001, 0.02, 0.04, 0.5], 0.1) == [True, True, True, False]
    assert benjamini_hochberg([0.2, 0.5], 0.1) == [False, False]
    assert benjamini_hochberg([], 0.1) == []


def test_agreement_statistics():
    a = np.array([1, 1, 0, 0, 1, 0])
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(a, 1 - a) < 0
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 12) < 0.001
    assert heterogeneity([50, 10], [100, 100]) < 0.001
    assert heterogeneity([50, 49], [100, 100]) > 0.5
    assert kish_ess(np.ones(10)) == pytest.approx(10)
    assert kish_ess(np.array([1.0, 100.0])) < 1.1


def test_trials_to_detect_drop_grows_as_drop_shrinks():
    assert trials_to_detect_drop(0.8, 0.05) > trials_to_detect_drop(0.8, 0.2) > 0


def test_logistic_recovers_signal_and_kmeans_separates_blobs():
    rng = np.random.default_rng(3)
    x = rng.random((400, 1))
    y = (rng.random(400) < x[:, 0]).astype(float)
    model = Logistic().fit(x, y)
    pred = model.predict(np.array([[0.1], [0.9]]))
    assert pred[0] < 0.35 < 0.65 < pred[1]
    blobs = np.vstack([rng.normal(0, 0.1, (30, 2)), rng.normal(3, 0.1, (30, 2))])
    assign, _, _ = kmeans(blobs, 2)
    assert len(set(assign[:30])) == 1 and len(set(assign[30:])) == 1 and assign[0] != assign[-1]
    assert silhouette(blobs, assign) > 0.8
