from __future__ import annotations

import math

from scipy import stats as sps


def z_value(conf: float = 0.95) -> float:
    return float(sps.norm.ppf(0.5 + conf / 2))


def t_value(df: float, conf: float = 0.95) -> float:
    return float(sps.t.ppf(0.5 + conf / 2, max(df, 1.0)))


def wilson(p: float, n: float, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion `p` observed on `n` (possibly effective, fractional) trials."""
    if n <= 0 or math.isnan(p):
        return (math.nan, math.nan)
    p = min(max(p, 0.0), 1.0)
    z = z_value(conf)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def korn_graubard(n_eff: float, df: float, conf: float = 0.95) -> float:
    """Shrink an effective sample size so a Wilson interval on it reflects few degrees of freedom."""
    z = z_value(conf)
    t = t_value(df, conf)
    return n_eff * (z / t) ** 2


def trials_to_detect_drop(p0: float, drop: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Trials per arm for a one-sided two-proportion test to detect `p0` falling by `drop`."""
    p1 = max(p0 - drop, 0.0)
    za = float(sps.norm.ppf(1 - alpha))
    zb = float(sps.norm.ppf(power))
    pbar = (p0 + p1) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    if drop <= 0:
        raise ValueError("drop must be positive")
    return int(math.ceil(num / (drop * drop)))
