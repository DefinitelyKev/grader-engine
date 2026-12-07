from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from ..analyze import Analysis, Condition, analyze, slice_estimate
from ..measure.compare import Comparison, compare_results, decide, more_data_factor
from ..measure.data import load_scope
from ..measure.estimate import estimate_data
from ..measure.predict import build_predictor
from ..stats import difference, trials_to_detect_drop
from ..store import Workspace
from ..types import Scope

SUITE_KEY = "regression_suite"
EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2}


@dataclass
class Check:
    """One slice the next checkpoint must not get worse on."""

    name: str
    condition: Condition | None
    baseline: float
    min_trials: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "condition": self.condition.to_dict() if self.condition else None,
            "baseline": self.baseline,
            "min_trials": self.min_trials,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Check:
        cond = Condition.from_dict(d["condition"]) if d.get("condition") else None
        return cls(d["name"], cond, d["baseline"], d["min_trials"])


@dataclass
class Suite:
    task: str | None
    source_policy: str | None
    checks: list[Check]

    def to_dict(self) -> dict[str, Any]:
        return {"task": self.task, "source_policy": self.source_policy, "checks": [c.to_dict() for c in self.checks]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Suite:
        return cls(d.get("task"), d.get("source_policy"), [Check.from_dict(c) for c in d["checks"]])


def build_suite(ws: Workspace, scope: Scope, analysis: Analysis | None = None, drop: float = 0.15) -> Suite:
    """Pin the overall rate and every significant weak slice, sized to catch a fall of `drop`."""
    analysis = analysis or analyze(ws, scope)
    data = load_scope(ws, scope, require_all_judges=True)
    overall = estimate_data(data).estimate.value
    checks = [Check("overall", None, overall, trials_to_detect_drop(max(overall, drop + 0.01), drop))]
    for s in analysis.slices:
        if s.significant and s.impact > 0:
            base = s.estimate.value
            trials = trials_to_detect_drop(max(base, drop + 0.01), drop)
            checks.append(Check(f"slice: {s.describe}", s.condition, base, trials))
    suite = Suite(scope.task, scope.policy, checks)
    ws.set_meta(SUITE_KEY, json.dumps(suite.to_dict()))
    return suite


def load_suite(ws: Workspace) -> Suite | None:
    raw = ws.get_meta(SUITE_KEY)
    return Suite.from_dict(json.loads(raw)) if raw else None


@dataclass
class CheckResult:
    name: str
    decision: str
    baseline: float
    candidate: float
    diff: float
    ci_low: float
    ci_high: float
    n_candidate: int
    min_trials: int


@dataclass
class GateResult:
    verdict: str
    overall: Comparison
    checks: list[CheckResult] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "overall": self.overall.to_dict(),
            "checks": [c.__dict__ for c in self.checks],
            "reasons": self.reasons,
        }


def gate(
    ws: Workspace,
    baseline: str,
    candidate: str,
    task: str | None = None,
    judges: list[str] | None = None,
    suite: Suite | None = None,
    tolerance: float = 0.05,
) -> GateResult:
    """Pass if the candidate is not worse than the baseline by more than `tolerance` and no check regressed."""
    da = load_scope(ws, Scope(baseline, task), judges, require_all_judges=True)
    db = load_scope(ws, Scope(candidate, task), judges, require_all_judges=True)
    if not da.episodes or not db.episodes:
        raise ValueError("Both the baseline and the candidate need judged episodes")
    overall = compare_results(estimate_data(da), estimate_data(db))
    suite = suite if suite is not None else load_suite(ws)
    ha, hb = build_predictor(da).h, build_predictor(db).h
    results: list[CheckResult] = []
    reasons: list[str] = []
    for check in suite.checks if suite else []:
        if check.condition is None:
            continue
        ma, mb = check.condition.mask(da.episodes), check.condition.mask(db.episodes)
        if mb.sum() == 0 or ma.sum() == 0:
            reasons.append(f"{check.name}: no candidate or baseline episodes match; not checked.")
            continue
        ea, eb = slice_estimate(da, ha, ma), slice_estimate(db, hb, mb)
        d = difference(ea, eb)
        results.append(
            CheckResult(
                check.name, decide(d), ea.value, eb.value, d.diff, d.ci_low, d.ci_high, int(mb.sum()), check.min_trials
            )
        )
        if mb.sum() < check.min_trials:
            reasons.append(
                f"{check.name}: {int(mb.sum())} candidate rollouts, {check.min_trials} needed to catch a drop."
            )
    regressed = [c.name for c in results if c.decision == "regressed"]
    unlabelled = [name for name, d in ((baseline, da), (candidate, db)) if d.n_labels == 0]
    if unlabelled:
        reasons.insert(
            0,
            f"No human labels for {' or '.join(unlabelled)}, so its judge rate is uncorrected and the gate cannot "
            "decide. Run `propose-labels` for it first.",
        )
        return GateResult("inconclusive", overall, results, reasons)
    if overall.decision == "regressed" or regressed:
        verdict = "fail"
        reasons.insert(
            0, "Regression: " + ", ".join((["overall"] if overall.decision == "regressed" else []) + regressed)
        )
    elif not math.isnan(overall.diff.ci_low) and overall.diff.ci_low > -tolerance:
        verdict = "pass"
        reasons.insert(
            0, f"Candidate is no more than {tolerance:.0%} worse overall at 95% confidence: {overall.summary()}"
        )
    else:
        verdict = "inconclusive"
        factor = more_data_factor(overall.diff)
        hint = f" About {factor:.1f}x the data would settle it." if math.isfinite(factor) else ""
        reasons.insert(0, f"Cannot rule out a drop of more than {tolerance:.0%}: {overall.summary()}.{hint}")
    return GateResult(verdict, overall, results, reasons)
