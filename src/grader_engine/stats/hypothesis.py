from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

from ..types import Estimate
from .intervals import z_value


@dataclass
class Difference:
    """B minus A, with a normal-approximation interval and two-sided p-value."""

    diff: float
    ci_low: float
    ci_high: float
    se: float
    p_value: float


def difference(a: Estimate, b: Estimate, conf: float = 0.95) -> Difference:
    if math.isnan(a.variance) or math.isnan(b.variance):
        return Difference(b.value - a.value, math.nan, math.nan, math.nan, math.nan)
    se = math.sqrt(a.variance + b.variance)
    diff = b.value - a.value
    z = z_value(conf)
    p = float(2 * sps.norm.sf(abs(diff) / se)) if se > 0 else (0.0 if diff != 0 else 1.0)
    return Difference(diff, diff - z * se, diff + z * se, se, p)


def benjamini_hochberg(p_values: list[float], q: float = 0.1) -> list[bool]:
    """Which hypotheses to reject while controlling the false discovery rate at `q`."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values)[order]
    below = ranked <= q * (np.arange(1, m + 1) / m)
    reject = np.zeros(m, dtype=bool)
    if below.any():
        cutoff = int(np.max(np.nonzero(below)[0]))
        reject[order[: cutoff + 1]] = True
    return [bool(x) for x in reject]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * sps.binom.cdf(min(only_a, only_b), n, 0.5)))


def heterogeneity(successes: list[int], totals: list[int]) -> float:
    """p-value that a rate is the same across groups (chi-square, or Fisher for two small groups)."""
    keep = [(s, t) for s, t in zip(successes, totals) if t > 0]
    if len(keep) < 2:
        return 1.0
    table = np.array([[s, t - s] for s, t in keep])
    if table.sum(axis=0).min() == 0:
        return 1.0
    if len(keep) == 2 and table.sum() < 100:
        return float(sps.fisher_exact(table)[1])
    return float(sps.chi2_contingency(table, correction=False)[1])


def cohen_kappa(a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Agreement beyond chance between two raters over categorical labels."""
    a = np.asarray(a)
    b = np.asarray(b)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    if len(a) == 0:
        return math.nan
    cats = sorted(set(a.tolist()) | set(b.tolist()), key=str)
    total = w.sum()
    po = float(np.sum(w * (a == b)) / total)
    pe = sum(float(np.sum(w * (a == c)) / total) * float(np.sum(w * (b == c)) / total) for c in cats)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def kish_ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    if len(w) == 0 or w.sum() == 0:
        return 0.0
    return float(w.sum() ** 2 / np.sum(w * w))
