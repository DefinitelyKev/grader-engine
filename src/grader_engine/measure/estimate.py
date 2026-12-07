from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..stats import labels_only, rectified_mean
from ..store import Workspace
from ..types import Estimate, Scope
from .data import ScopeData, load_scope
from .predict import build_predictor


@dataclass
class EstimateResult:
    """A corrected success rate, with what the judge alone and the labels alone would have said."""

    scope: Scope
    estimate: Estimate
    labels_only: Estimate | None
    judge_rates: dict[str, float]
    predictor: str
    design: str
    judge_value: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope.__dict__,
            "estimate": self.estimate.to_dict(),
            "labels_only": self.labels_only.to_dict() if self.labels_only else None,
            "judge_rates": self.judge_rates,
            "predictor": self.predictor,
            "design": self.design,
            "judge_value": self.judge_value,
            "warnings": self.warnings,
        }


def estimate(
    ws: Workspace,
    scope: Scope,
    judges: list[str] | None = None,
    calibrate: str = "auto",
    conf: float = 0.95,
) -> EstimateResult:
    data = load_scope(ws, scope, judges, require_all_judges=True)
    if not data.episodes:
        raise ValueError(f"No episodes with verdicts for {scope.describe()}")
    return estimate_data(data, calibrate=calibrate, conf=conf)


def estimate_data(
    data: ScopeData, judge: str | None = None, calibrate: str = "auto", conf: float = 0.95
) -> EstimateResult:
    pred = build_predictor(data, judge, calibrate)
    est = rectified_mean(pred.h, data.y, data.sampling, conf=conf)
    lab = labels_only(data.y, data.sampling, conf=conf) if data.n_labels else None
    judge_rates = {key: float(np.nanmean(data.passed[:, j])) for j, key in enumerate(data.judges)}
    value = est.n_eff - lab.n_eff if lab is not None else 0.0
    warnings = list(data.warnings) + list(est.warnings)
    return EstimateResult(
        scope=data.scope,
        estimate=est,
        labels_only=lab,
        judge_rates=judge_rates,
        predictor=pred.name,
        design=data.design,
        judge_value=float(value),
        warnings=warnings,
    )
