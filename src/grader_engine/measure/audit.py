from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..stats import cohen_kappa, heterogeneity, kish_ess, wilson
from ..store import Workspace
from ..types import Scope
from .data import ScopeData, load_scope, resolve_judges
from .estimate import estimate_data

SAFE_ERROR = 0.10


@dataclass
class Rate:
    """A weighted proportion with a Wilson interval on its effective sample size."""

    value: float
    ci_low: float
    ci_high: float
    n: int

    @classmethod
    def of(cls, hits: np.ndarray, weights: np.ndarray) -> Rate:
        n = len(hits)
        if n == 0:
            return cls(math.nan, math.nan, math.nan, 0)
        value = float(np.average(hits, weights=weights))
        low, high = wilson(value, kish_ess(weights))
        return cls(value, low, high, n)


@dataclass
class JudgeAudit:
    judge: str
    n_labelled: int
    counts: dict[str, int]
    sensitivity: Rate
    specificity: Rate
    false_accept: Rate
    false_reject: Rate
    accuracy: Rate
    balanced_accuracy: float
    kappa: float
    by_failure_type: list[dict[str, Any]]
    by_group: dict[str, list[dict[str, Any]]]
    heterogeneity: dict[str, float]
    calibration: dict[str, float] | None
    failure_type_accuracy: Rate | None
    dark_current: list[dict[str, Any]]
    judge_value: float
    cost: dict[str, float]
    trust: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit(ws: Workspace, scope: Scope, judges: list[str] | None = None) -> list[JudgeAudit]:
    keys = resolve_judges(ws, judges)
    data = load_scope(ws, scope, keys)
    null_data = load_scope(ws, Scope(policy=scope.policy, task=scope.task, kind="null"), keys)
    return [audit_judge(data, key, null_data) for key in keys]


def audit_judge(data: ScopeData, key: str, null_data: ScopeData | None = None) -> JudgeAudit:
    j = data.column(key)
    has = ~np.isnan(data.passed[:, j])
    mask = has & data.labelled
    y = data.y[mask].astype(bool)
    pred = data.passed[mask, j].astype(bool)
    w = 1.0 / data.pi[mask]
    eps = [e for e, m in zip(data.episodes, mask) if m]

    tp, fp = int(np.sum(pred & y)), int(np.sum(pred & ~y))
    tn, fn = int(np.sum(~pred & ~y)), int(np.sum(~pred & y))
    sens = Rate.of(pred[y].astype(float), w[y])
    spec = Rate.of((~pred[~y]).astype(float), w[~y])
    far = Rate.of(pred[~y].astype(float), w[~y])
    frr = Rate.of((~pred[y]).astype(float), w[y])
    acc = Rate.of((pred == y).astype(float), w)
    bal = float(np.nanmean([sens.value, spec.value])) if len(y) else math.nan
    kappa = cohen_kappa(pred, y, w) if len(y) else math.nan

    by_type: list[dict[str, Any]] = []
    fail_types = [data.labels[e.id].failure_type or "unspecified" for e, yy in zip(eps, y) if not yy]
    fail_pred = pred[~y]
    fail_w = w[~y]
    for t in sorted(set(fail_types)):
        sel = np.array([ft == t for ft in fail_types])
        r = Rate.of(fail_pred[sel].astype(float), fail_w[sel])
        by_type.append({"failure_type": t, "n": r.n, "missed": asdict(r)})
    by_type.sort(key=lambda d: -d["missed"]["value"] if not math.isnan(d["missed"]["value"]) else 1)

    by_group: dict[str, list[dict[str, Any]]] = {}
    het: dict[str, float] = {}
    for attr in ("policy", "task"):
        groups = sorted({getattr(e, attr) for e in eps})
        rows = []
        fa_s, fa_t, fr_s, fr_t = [], [], [], []
        for g in groups:
            sel = np.array([getattr(e, attr) == g for e in eps])
            fa = Rate.of(pred[sel & ~y].astype(float), w[sel & ~y])
            fr = Rate.of((~pred[sel & y]).astype(float), w[sel & y])
            rows.append({attr: g, "false_accept": asdict(fa), "false_reject": asdict(fr)})
            fa_s.append(int(np.sum(pred[sel & ~y])))
            fa_t.append(int(np.sum(sel & ~y)))
            fr_s.append(int(np.sum(~pred[sel & y])))
            fr_t.append(int(np.sum(sel & y)))
        by_group[attr] = rows
        het[f"false_accept_by_{attr}"] = heterogeneity(fa_s, fa_t)
        het[f"false_reject_by_{attr}"] = heterogeneity(fr_s, fr_t)

    calib = None
    scores = data.probs[mask, j]
    if len(scores) and np.any((scores > 0) & (scores < 1)):
        brier = float(np.average((scores - y) ** 2, weights=w))
        bins = np.clip((scores * 10).astype(int), 0, 9)
        ece = 0.0
        for b in range(10):
            sel = bins == b
            if sel.any():
                ece += (
                    w[sel].sum()
                    / w.sum()
                    * abs(np.average(scores[sel], weights=w[sel]) - np.average(y[sel], weights=w[sel]))
                )
        calib = {"brier": brier, "ece": float(ece)}

    ft_acc = None
    pairs = []
    for e, yy in zip(eps, y):
        v = data.verdicts[e.id].get(key)
        lab = data.labels[e.id]
        if not yy and v is not None and v.failure_type and lab.failure_type:
            pairs.append(float(v.failure_type == lab.failure_type))
    if pairs:
        ft_acc = Rate.of(np.array(pairs), np.ones(len(pairs)))

    dark = dark_current(null_data, key) if null_data is not None and key in null_data.judges else []

    value = 0.0
    if mask.any():
        sub = data.subset(has)
        value = estimate_data(sub, judge=key, calibrate="never").judge_value

    costs = [v.cost_usd for vs in data.verdicts.values() if (v := vs.get(key)) is not None and v.cost_usd is not None]
    lat = [v.latency_s for vs in data.verdicts.values() if (v := vs.get(key)) is not None and v.latency_s is not None]
    cost = {
        "mean_cost_usd": float(np.mean(costs)) if costs else math.nan,
        "mean_latency_s": float(np.mean(lat)) if lat else math.nan,
    }

    trust, reasons = _trust(len(y), far, frr, kappa, dark, het)
    return JudgeAudit(
        judge=key,
        n_labelled=len(y),
        counts={"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        sensitivity=sens,
        specificity=spec,
        false_accept=far,
        false_reject=frr,
        accuracy=acc,
        balanced_accuracy=bal,
        kappa=float(kappa),
        by_failure_type=by_type,
        by_group=by_group,
        heterogeneity=het,
        calibration=calib,
        failure_type_accuracy=ft_acc,
        dark_current=dark,
        judge_value=value,
        cost=cost,
        trust=trust,
        reasons=reasons,
    )


def dark_current(null_data: ScopeData, key: str) -> list[dict[str, Any]]:
    """How often the judge passes episodes built so that passing is wrong, per null transform."""
    j = null_data.column(key)
    out = []
    for kind in sorted({e.kind for e in null_data.episodes}):
        sel = np.array([e.kind == kind for e in null_data.episodes]) & ~np.isnan(null_data.passed[:, j])
        hits = null_data.passed[sel, j]
        r = Rate.of(hits, np.ones(len(hits)))
        out.append({"transform": kind.removeprefix("null:"), "n": int(sel.sum()), "passed": asdict(r)})
    return out


def _trust(
    n: int, far: Rate, frr: Rate, kappa: float, dark: list[dict[str, Any]], het: dict[str, float]
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if n < 10:
        return "unknown", [f"Only {n} labelled episodes: label more before trusting this judge."]
    if not math.isnan(kappa) and kappa < 0.2:
        reasons.append(f"Agreement with humans is near chance (kappa {kappa:.2f}).")
        return "do-not-use", reasons
    alone = True
    for rate, what, outcome in ((far, "False-accept", "failures"), (frr, "False-reject", "successes")):
        if math.isnan(rate.ci_high):
            alone = False
            reasons.append(f"{what} rate unknown: no labelled {outcome} yet.")
        elif rate.ci_high > SAFE_ERROR:
            alone = False
            reasons.append(f"{what} rate could be as high as {rate.ci_high:.0%}.")
    for d in dark:
        if d["passed"]["ci_high"] > SAFE_ERROR:
            alone = False
            reasons.append(
                f"Passes {d['passed']['value']:.0%} of {d['n']} '{d['transform']}' null episodes"
                f" (could be as high as {d['passed']['ci_high']:.0%})."
            )
    for name, p in het.items():
        if p < 0.05:
            reasons.append(f"Error differs across groups ({name.replace('_', ' ')}, p={p:.3f}): correct per group.")
    if alone:
        return "use-alone", reasons or ["Error rates are bounded below 10% on this scope."]
    return "use-with-correction", reasons
