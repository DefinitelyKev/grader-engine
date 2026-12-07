from __future__ import annotations

from typing import Any

from ..measure.data import ScopeData, load_scope
from ..measure.predict import build_predictor, candidate_predictors
from ..stats import labels_only, rectified_mean
from ..store import Workspace
from ..types import Scope


def judge_values(data: ScopeData) -> list[dict[str, Any]]:
    """What each judge signal (raw judges and calibrated models of them) is worth in human labels.

    `n_eff` is the labels-only sample size that would give the same interval; `gain` is how many
    labels the signal adds on top of the ones you have; `used` marks the signal the estimate uses.
    """
    if data.n_labels == 0 or not data.judges:
        return []
    base = labels_only(data.y, data.sampling)
    used = build_predictor(data).name
    rows: list[dict[str, Any]] = []
    for c in candidate_predictors(data):
        est = rectified_mean(c.h, data.y, data.sampling)
        rows.append(
            {
                "judge": c.name,
                "n_eff": est.n_eff,
                "gain": est.n_eff - base.n_eff,
                "lam": est.lam,
                "half_width": est.half_width,
                "used": c.name == used,
            }
        )
    rows.sort(key=lambda r: -r["n_eff"])
    return rows


def judge_values_for(ws: Workspace, scope: Scope, judges: list[str] | None = None) -> list[dict[str, Any]]:
    return judge_values(load_scope(ws, scope, judges, require_all_judges=True))
