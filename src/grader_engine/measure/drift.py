from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..stats import cohen_kappa, mcnemar_exact, z_value
from ..store import Workspace
from ..types import Scope
from .data import judge_key, load_scope


@dataclass
class Drift:
    """How a judge's verdicts changed between two versions on the same episodes."""

    judge: str
    old: str
    new: str
    n_paired: int
    agreement: float
    kappa: float
    newly_passed: int
    newly_failed: int
    pass_rate_change: float
    ci_low: float
    ci_high: float
    accuracy_old: float
    accuracy_new: float
    n_labelled: int
    accuracy_p_value: float
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def judge_drift(ws: Workspace, judge: str, old: str, new: str, scope: Scope | None = None) -> Drift:
    ko, kn = judge_key(judge, old), judge_key(judge, new)
    data = load_scope(ws, scope or Scope(), [ko, kn], require_all_judges=True)
    a, b = data.passed[:, 0].astype(bool), data.passed[:, 1].astype(bool)
    n = len(a)
    if n == 0:
        raise ValueError(f"No episodes judged by both {ko} and {kn}")
    up = int(np.sum(~a & b))
    down = int(np.sum(a & ~b))
    change = (up - down) / n
    se = math.sqrt(max(up + down - (up - down) ** 2 / n, 0.0)) / n
    z = z_value()
    lab = data.labelled
    y = data.y[lab].astype(bool)
    acc_old = float(np.mean(a[lab] == y)) if lab.any() else math.nan
    acc_new = float(np.mean(b[lab] == y)) if lab.any() else math.nan
    right_old_only = int(np.sum((a[lab] == y) & (b[lab] != y)))
    right_new_only = int(np.sum((a[lab] != y) & (b[lab] == y)))
    p = mcnemar_exact(right_old_only, right_new_only)
    low, high = change - z * se, change + z * se
    if low > 0.02 or high < -0.02:
        verdict = "drifted: re-audit before reusing corrections made with the old version"
    elif up + down == 0:
        verdict = "identical verdicts"
    else:
        verdict = "no detectable shift in pass rate"
    return Drift(
        judge=judge,
        old=old,
        new=new,
        n_paired=n,
        agreement=float(np.mean(a == b)),
        kappa=cohen_kappa(a, b),
        newly_passed=up,
        newly_failed=down,
        pass_rate_change=change,
        ci_low=low,
        ci_high=high,
        accuracy_old=acc_old,
        accuracy_new=acc_new,
        n_labelled=int(lab.sum()),
        accuracy_p_value=p,
        verdict=verdict,
    )
