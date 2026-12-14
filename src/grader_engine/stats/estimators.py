from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..types import Estimate
from .intervals import korn_graubard, wilson

LAMBDA_GRID = np.linspace(0.0, 1.0, 21)
# Pseudo-observations of maximal residual variance (0.25) blended into small label sets, so a
# handful of labels that all agree with the judge cannot produce a zero-width interval.
PRIOR_WEIGHT = 1.0


@dataclass
class Phase:
    """One sampling step: a labelling round, or a set of labels treated as one random sample.

    domain: episodes this phase speaks for. pi: their probability of being chosen in it (1 for
    episodes already labelled when it ran, which count as known values; NaN outside the domain).
    sel: episodes whose label this phase may use (known before it, or chosen in it and labelled).
    """

    domain: np.ndarray
    pi: np.ndarray
    sel: np.ndarray

    def subset(self, mask: np.ndarray) -> Phase:
        return Phase(self.domain[mask], self.pi[mask], self.sel[mask])


@dataclass
class Design:
    """How the labels were chosen, as a sequence of phases.

    Each phase gives its own unbiased estimate of the episodes it covers. A phase's error has mean
    zero given every earlier phase, so the errors are uncorrelated and the estimates can be averaged
    with weights fixed by the design; the variance of the average is the weighted sum of variances.
    """

    phases: list[Phase] = field(default_factory=list)

    @classmethod
    def single(cls, pi: np.ndarray, y: np.ndarray) -> Design:
        """All episodes, with each labelled one chosen with probability `pi`."""
        pi = np.asarray(pi, dtype=float)
        labelled = ~np.isnan(np.asarray(y, dtype=float))
        return cls([Phase(np.ones(len(pi), dtype=bool), np.where(labelled, pi, np.nan), labelled)])

    def subset(self, mask: np.ndarray) -> Design:
        mask = np.asarray(mask, dtype=bool)
        return Design([p.subset(mask) for p in self.phases])

    def strata(self) -> list[tuple[np.ndarray, list[int]]]:
        """Groups of episodes covered by the same phases, with those phases."""
        if not self.phases:
            return []
        cover = np.column_stack([p.domain for p in self.phases])
        out = []
        for key in {tuple(row) for row in cover}:
            mask = np.all(cover == np.array(key), axis=1)
            out.append((mask, [k for k, inside in enumerate(key) if inside]))
        return out

    def phase_weights(self, mask: np.ndarray, phases: list[int]) -> dict[int, float]:
        """Weights for averaging phases over one stratum, fixed by the design before any label is seen.

        A phase's sampling variance scales with sum((1 - pi) / pi) over its candidates; weights are
        inverse to it. A phase that knows every episode in the stratum takes all the weight.
        """
        usable = [k for k in phases if (self.phases[k].sel & mask).any()]
        if not usable:
            return {}
        spread = {}
        for k in usable:
            p = self.phases[k].pi[mask & self.phases[k].domain]
            p = p[np.isfinite(p)]
            spread[k] = float(np.sum((1 - p) / p)) if len(p) else 1.0
        exact = [k for k in usable if spread[k] == 0]
        if exact:
            return {exact[-1]: 1.0}
        inv = {k: 1.0 / v for k, v in spread.items()}
        total = sum(inv.values())
        return {k: v / total for k, v in inv.items()}

    def label_weights(self, n: int) -> np.ndarray:
        """How many episodes each label stands for in the combined estimate (0 where unused)."""
        w = np.zeros(n)
        for mask, phases in self.strata():
            for k, q in self.phase_weights(mask, phases).items():
                ph = self.phases[k]
                use = mask & ph.sel
                w[use] += q / ph.pi[use]
        return w


def _shrunk(theta: float, n: int) -> float:
    return min(max((n * theta + 2) / (n + 4), 0.0), 1.0)


def _phase_total(h: np.ndarray, y: np.ndarray, ph: Phase, mask: np.ndarray, lam: float) -> tuple[float, float]:
    """Difference estimate of the outcome total over the phase's domain within `mask`, and its variance."""
    d = mask & ph.domain
    s = mask & ph.sel
    pi = ph.pi[s]
    w = 1.0 / pi
    r = y[s] - lam * h[s]
    c = float(np.sum(w * r) / np.sum(w))
    total = lam * float(h[d].sum()) + c * int(d.sum()) + float(np.sum(w * (r - c)))
    sq = (r - c) ** 2
    n_sampled = int(np.sum(pi < 1))
    sq = (sq * n_sampled + 0.25 * PRIOR_WEIGHT) / (n_sampled + PRIOR_WEIGHT)
    return total, float(np.sum((1 - pi) * w * w * sq))


def _combined(h: np.ndarray, y: np.ndarray, design: Design, lam: float) -> tuple[float, float, int]:
    """Total over all episodes, its variance, and how many episodes no label could correct."""
    total, var, uncorrected = 0.0, 0.0, 0
    for mask, phases in design.strata():
        weights = design.phase_weights(mask, phases)
        if not weights:
            total += float(h[mask].sum())
            uncorrected += int(mask.sum())
            continue
        for k, q in weights.items():
            t, v = _phase_total(h, y, design.phases[k], mask, lam)
            total += q * t
            var += q * q * v
    return total, var, uncorrected


def rectified_mean(
    h: np.ndarray,
    y: np.ndarray,
    pi: np.ndarray | Design,
    conf: float = 0.95,
    lam: float | None = None,
    superpopulation: bool = True,
) -> Estimate:
    """Prediction-powered estimate of a mean outcome.

    h: judge prediction for every episode, in [0, 1]. y: outcome where labelled, NaN elsewhere.
    pi: the sampling design, or for a single random sample each labelled episode's probability of
    having been labelled. lam: weight on the judge; None picks the variance-minimising value in [0, 1].
    """
    h = np.asarray(h, dtype=float)
    y = np.asarray(y, dtype=float)
    n_total = len(h)
    if n_total == 0:
        raise ValueError("No episodes in scope")
    design = pi if isinstance(pi, Design) else Design.single(pi, y)
    labelled = ~np.isnan(y)
    n = int(labelled.sum())
    if n == 0:
        return Estimate(
            value=float(np.mean(h)),
            ci_low=math.nan,
            ci_high=math.nan,
            n_episodes=n_total,
            n_labels=0,
            n_eff=0.0,
            method="judge-only",
            lam=1.0,
            variance=math.nan,
            warnings=[
                "No human labels: this is the judges' mean success probability (their scores), not a corrected "
                "estimate."
            ],
        )
    for ph in design.phases:
        p = ph.pi[ph.sel]
        if np.any(np.isnan(p)) or np.any(p <= 0) or np.any(p > 1):
            raise ValueError("Inclusion probabilities of labelled episodes must be in (0, 1]")

    if lam is None:
        fits = [(_combined(h, y, design, float(lmb)), float(lmb)) for lmb in LAMBDA_GRID]
        (total, var_ht, uncorrected), lam = min(fits, key=lambda t: (t[0][1], t[1]))
    else:
        total, var_ht, uncorrected = _combined(h, y, design, lam)
    theta = total / n_total
    var_ht /= n_total * n_total

    shrunk = _shrunk(theta, n_total)
    var = var_ht + (shrunk * (1 - shrunk) / n_total if superpopulation else 0.0)
    n_eff = shrunk * (1 - shrunk) / var if var > 0 else float(n_total)
    n_eff = min(n_eff, float(n_total)) if superpopulation else n_eff
    sampled = sum(int(np.sum(ph.sel & (ph.pi < 1))) for ph in design.phases)
    n_adj = korn_graubard(n_eff, max(sampled - 1, 1), conf) if var_ht > 0 else n_eff
    value = min(max(theta, 0.0), 1.0)
    low, high = wilson(value, n_adj, conf)
    warnings: list[str] = []
    if n < 10:
        warnings.append(f"Only {n} labels: the interval is honest but wide.")
    if uncorrected:
        warnings.append(
            f"{uncorrected} episodes have no label that can stand for them; their part of the estimate is the "
            "judge's uncorrected rate and the interval does not cover its error."
        )
    return Estimate(
        value=value,
        ci_low=low,
        ci_high=high,
        n_episodes=n_total,
        n_labels=n,
        n_eff=float(n_eff),
        method="ppi" if lam > 0 else "labels-only",
        lam=float(lam),
        variance=float(var),
        warnings=warnings,
    )


def labels_only(y: np.ndarray, pi: np.ndarray | Design, conf: float = 0.95) -> Estimate:
    """The same estimator with the judge switched off: what the labels alone support."""
    return rectified_mean(np.zeros(len(y)), y, pi, conf=conf, lam=0.0)
