from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..stats import Difference, difference, z_value
from ..store import Workspace
from ..types import Scope
from .estimate import EstimateResult, estimate


@dataclass
class Comparison:
    """Candidate minus baseline, and what that difference supports."""

    baseline: EstimateResult
    candidate: EstimateResult
    diff: Difference
    decision: str
    margin: float
    more_data_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "diff": self.diff.__dict__,
            "decision": self.decision,
            "margin": self.margin,
            "more_data_factor": self.more_data_factor,
        }

    def summary(self) -> str:
        d = self.diff
        line = f"{self.decision}: {d.diff:+.1%} (95% CI {d.ci_low:+.1%} to {d.ci_high:+.1%}, p={d.p_value:.3f})"
        if self.decision == "inconclusive" and math.isfinite(self.more_data_factor):
            line += f"; about {self.more_data_factor:.1f}x the labels and rollouts would resolve a difference this size"
        return line


def decide(diff: Difference, margin: float = 0.0, equivalence: float = 0.05) -> str:
    """improved / regressed / equivalent / inconclusive from a difference interval."""
    if math.isnan(diff.ci_low):
        return "inconclusive"
    if diff.ci_low > margin:
        return "improved"
    if diff.ci_high < -margin:
        return "regressed"
    if -equivalence <= diff.ci_low and diff.ci_high <= equivalence:
        return "equivalent"
    return "inconclusive"


def more_data_factor(diff: Difference, conf: float = 0.95) -> float:
    """How many times the current data a difference of this size needs to clear zero."""
    if math.isnan(diff.se) or diff.diff == 0:
        return math.inf
    target = abs(diff.diff) / z_value(conf)
    return max(1.0, (diff.se / target) ** 2)


def compare_results(
    baseline: EstimateResult, candidate: EstimateResult, margin: float = 0.0, conf: float = 0.95
) -> Comparison:
    d = difference(baseline.estimate, candidate.estimate, conf)
    return Comparison(baseline, candidate, d, decide(d, margin), margin, more_data_factor(d, conf))


def compare(
    ws: Workspace,
    baseline: Scope,
    candidate: Scope,
    judges: list[str] | None = None,
    margin: float = 0.0,
    conf: float = 0.95,
) -> Comparison:
    a = estimate(ws, baseline, judges, conf=conf)
    b = estimate(ws, candidate, judges, conf=conf)
    return compare_results(a, b, margin, conf)
