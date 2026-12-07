from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..measure.data import ScopeData
from ..stats import Difference, benjamini_hochberg, difference, rectified_mean
from ..types import Episode, Estimate

MAX_CATEGORIES = 6


@dataclass(frozen=True)
class Condition:
    """A test on one episode attribute: `object = cylinder`, `start_x <= 0.12`."""

    attribute: str
    op: str
    value: str | float

    def matches(self, episode: Episode) -> bool:
        v = episode.attributes.get(self.attribute)
        if v is None:
            return False
        if self.op == "=":
            return str(v) == str(self.value)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if self.op == "<=":
            return float(v) <= float(self.value)
        if self.op == ">":
            return float(v) > float(self.value)
        raise ValueError(f"Unknown operator {self.op!r}")

    def mask(self, episodes: list[Episode]) -> np.ndarray:
        return np.array([self.matches(e) for e in episodes], dtype=bool)

    def describe(self) -> str:
        value = f"{self.value:.4g}" if isinstance(self.value, float) else self.value
        return f"{self.attribute} {self.op} {value}"

    def to_dict(self) -> dict[str, Any]:
        return {"attribute": self.attribute, "op": self.op, "value": self.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Condition:
        return cls(d["attribute"], d["op"], d["value"])


@dataclass
class Slice:
    """A condition under which the policy does better or worse than in the rest of the scope."""

    condition: Condition
    n_episodes: int
    n_labels: int
    estimate: Estimate
    rest: Estimate
    diff: Difference
    share: float
    impact: float
    corrected: bool
    significant: bool = False

    @property
    def describe(self) -> str:
        return self.condition.describe()

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition.to_dict(),
            "describe": self.describe,
            "n_episodes": self.n_episodes,
            "n_labels": self.n_labels,
            "estimate": self.estimate.to_dict(),
            "rest": self.rest.to_dict(),
            "diff": self.diff.__dict__,
            "share": self.share,
            "impact": self.impact,
            "corrected": self.corrected,
            "significant": self.significant,
        }


def candidate_conditions(episodes: list[Episode]) -> list[Condition]:
    """One condition per category of each attribute, or quartile splits for numeric attributes."""
    keys = sorted({k for e in episodes for k in e.attributes})
    out: list[Condition] = []
    for key in keys:
        present = [v for e in episodes if (v := e.attributes.get(key)) is not None]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present)
        distinct = sorted(set(map(str, present)))
        if numeric and len(distinct) > MAX_CATEGORIES:
            arr = np.array(present, dtype=float)
            for t in sorted({float(np.quantile(arr, q)) for q in (0.25, 0.5, 0.75)}):
                out.append(Condition(key, "<=", t))
                out.append(Condition(key, ">", t))
        elif len(distinct) >= 2:
            out.extend(Condition(key, "=", d) for d in distinct)
    return out


def scope_lambda(data: ScopeData, h: np.ndarray) -> float:
    """The judge weight fitted on the whole scope, reused in slices where too few labels fall to fit it."""
    if data.n_labels == 0:
        return 1.0
    return rectified_mean(h, data.y, data.sampling).lam


def slice_estimate(data: ScopeData, h: np.ndarray, mask: np.ndarray, lam: float | None = None) -> Estimate:
    sampling = data.sampling.subset(mask)
    return rectified_mean(h[mask], data.y[mask], sampling, lam=scope_lambda(data, h) if lam is None else lam)


def find_slices(data: ScopeData, h: np.ndarray, min_size: int = 5, fdr: float = 0.1) -> list[Slice]:
    """Estimate success in every attribute slice, test each against its complement, control the FDR."""
    n = len(data.episodes)
    lam = scope_lambda(data, h)
    slices: list[Slice] = []
    for cond in candidate_conditions(data.episodes):
        mask = cond.mask(data.episodes)
        size = int(mask.sum())
        if size < min_size or n - size < min_size:
            continue
        inside = slice_estimate(data, h, mask, lam)
        rest = slice_estimate(data, h, ~mask, lam)
        share = size / n
        slices.append(
            Slice(
                condition=cond,
                n_episodes=size,
                n_labels=inside.n_labels,
                estimate=inside,
                rest=rest,
                diff=difference(rest, inside),
                share=share,
                impact=share * (rest.value - inside.value),
                corrected=inside.n_labels > 0 and rest.n_labels > 0,
            )
        )
    # A condition and its complement (position = near / far, x <= t / x > t) are one hypothesis.
    groups: dict[bytes, list[Slice]] = {}
    for s in slices:
        if s.corrected and not math.isnan(s.diff.p_value):
            m = s.condition.mask(data.episodes)
            groups.setdefault((m if not m[0] else ~m).tobytes(), []).append(s)
    tests = list(groups.values())
    for group, rej in zip(tests, benjamini_hochberg([g[0].diff.p_value for g in tests], fdr)):
        for s in group:
            s.significant = rej
    slices.sort(key=lambda s: (not s.significant, -s.impact))
    return slices
