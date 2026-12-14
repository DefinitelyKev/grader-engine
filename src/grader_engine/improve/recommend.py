from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..analyze import Analysis, analyze
from ..measure.audit import JudgeAudit, audit
from ..measure.data import load_scope
from ..measure.estimate import EstimateResult, estimate
from ..measure.predict import build_predictor
from ..stats import z_value
from ..store import Workspace
from ..types import Scope

MISS_RATE_ALERT = 0.3
HARVEST_THRESHOLD = 0.95


@dataclass
class Recommendation:
    """One next action, with the evidence behind it. Higher priority first."""

    kind: str
    priority: float
    title: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)
    episode_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def recommend(
    ws: Workspace,
    scope: Scope,
    judges: list[str] | None = None,
    est: EstimateResult | None = None,
    audits: list[JudgeAudit] | None = None,
    analysis: Analysis | None = None,
    target_half_width: float = 0.05,
) -> list[Recommendation]:
    est = est or estimate(ws, scope, judges)
    audits = audits if audits is not None else audit(ws, scope, judges)
    analysis = analysis or analyze(ws, scope, judges)
    recs: list[Recommendation] = []
    recs += _measurement(est, target_half_width)
    recs += _judges(audits)
    recs += _data(ws, scope, judges, analysis)
    recs.sort(key=lambda r: -r.priority)
    return recs


def _measurement(est: EstimateResult, target: float) -> list[Recommendation]:
    e = est.estimate
    if e.n_labels == 0:
        return [
            Recommendation(
                "label",
                0.95,
                "Label a first batch of episodes",
                "There are no human labels, so the success rate is the judges' mean score with no correction. "
                "Run `propose-labels` for a batch of 20 to 30.",
                {"judge_rates": est.judge_rates},
            )
        ]
    if math.isnan(e.half_width) or e.half_width <= target:
        return []
    z = z_value()
    p = min(max(e.value, 0.05), 0.95)
    needed_eff = z * z * p * (1 - p) / (target * target)
    per_label = e.n_eff / max(e.n_labels, 1)
    more_labels = max(0, int(math.ceil((needed_eff - e.n_eff) / max(per_label, 1.0))))
    unlabelled = e.n_episodes - e.n_labels
    detail = f"The interval is ±{e.half_width:.1%}. Reaching ±{target:.0%} needs an effective sample of about {needed_eff:.0f}."
    if needed_eff > e.n_episodes or more_labels > unlabelled:
        title = f"Run more rollouts: {e.n_episodes} cannot give ±{target:.0%}"
        detail += (
            f" The rollouts themselves limit it, so labelling all {unlabelled} unlabelled episodes would not get there."
            f" Run about {needed_eff:.0f} rollouts in total and keep labelling in rounds."
        )
    else:
        title = f"Label about {more_labels} more episodes to tighten the estimate"
        detail += (
            f" At the current {per_label:.1f} effective episodes per label that is about {more_labels} more labels."
        )
    return [
        Recommendation(
            "label",
            0.9 if e.half_width > 0.1 else 0.6,
            title,
            detail,
            {"half_width": e.half_width, "n_labels": e.n_labels, "n_eff": e.n_eff, "target": target},
        )
    ]


def _judges(audits: list[JudgeAudit]) -> list[Recommendation]:
    recs: list[Recommendation] = []
    for a in audits:
        if a.trust == "do-not-use":
            recs.append(
                Recommendation("fix-judge", 0.85, f"Stop relying on {a.judge}", " ".join(a.reasons), {"kappa": a.kappa})
            )
        for row in a.by_failure_type:
            miss = row["missed"]
            if row["n"] >= 3 and miss["value"] >= MISS_RATE_ALERT:
                recs.append(
                    Recommendation(
                        "fix-judge",
                        0.7 + 0.2 * min(miss["value"], 1.0),
                        f"{a.judge} passes {miss['value']:.0%} of '{row['failure_type']}' failures",
                        f"Of {row['n']} labelled '{row['failure_type']}' failures the judge called "
                        f"{miss['value']:.0%} a success (95% CI {miss['ci_low']:.0%} to {miss['ci_high']:.0%}). "
                        "Give it a view where this failure is visible, add the failure to its prompt, or pair it "
                        "with a judge that catches it.",
                        {"judge": a.judge, **row},
                    )
                )
        for d in a.dark_current:
            if d["passed"]["value"] > 0.1:
                recs.append(
                    Recommendation(
                        "fix-judge",
                        0.8,
                        f"{a.judge} passes {d['passed']['value']:.0%} of '{d['transform']}' null episodes",
                        "These episodes are built so that passing is wrong. A judge that passes them is reporting "
                        "signal where there is none; check what it is keying on.",
                        {"judge": a.judge, **d},
                    )
                )
    return recs


def _data(ws: Workspace, scope: Scope, judges: list[str] | None, analysis: Analysis) -> list[Recommendation]:
    recs: list[Recommendation] = []
    data = load_scope(ws, scope, judges, require_all_judges=True)
    pred = build_predictor(data)
    good = np.where(data.labelled, data.y == 1, pred.calibrated & (pred.h >= HARVEST_THRESHOLD))
    weak = [s for s in analysis.slices if s.significant and s.impact > 0]
    for s in weak:
        recs.append(
            Recommendation(
                "collect",
                min(1.0, 0.5 + s.impact * 2),
                f"Collect demonstrations where {s.describe}",
                f"Success is {s.estimate.value:.0%} ({s.estimate.ci_low:.0%} to {s.estimate.ci_high:.0%}) when "
                f"{s.describe}, against {s.rest.value:.0%} otherwise. These episodes are {s.share:.0%} of rollouts, "
                f"so matching the rest would add about {s.impact:.1%} to overall success.",
                {"slice": s.to_dict()},
            )
        )
        mask = s.condition.mask(data.episodes) & good
        harvest = [e.id for e, m in zip(data.episodes, mask) if m]
        if harvest:
            recs.append(
                Recommendation(
                    "harvest",
                    min(0.9, 0.45 + s.impact * 2),
                    f"Add {len(harvest)} successful rollouts where {s.describe} to the training set",
                    "The policy already succeeded on these episodes in its weakest condition. Adding its own "
                    "successes there is cheap, on-distribution data (the DAgger idea without a human driving).",
                    {"slice": s.describe},
                    harvest,
                )
            )
    onsets = analysis.localization.onsets
    for c in analysis.clusters.clusters:
        traced = [onsets[e] for e in c.episode_ids if e in onsets]
        inside = [e for e in c.episode_ids if e in onsets and onsets[e].progress is None]
        if len(traced) >= 3 and len(inside) / len(traced) >= 0.6:
            unlabelled = [e for e in inside if e not in data.labels]
            recs.append(
                Recommendation(
                    "label",
                    0.75,
                    f"{len(inside)} episodes called failures never leave the envelope of successful runs",
                    "Their trajectories look like successes all the way through, so the judge may be rejecting "
                    "good rollouts. Label these first: if they are successes, the judge's false-reject rate is "
                    "understated and its prompt or camera view needs fixing.",
                    {"cluster": c.id, "inside_envelope": len(inside), "traced": len(traced)},
                    unlabelled or inside,
                )
            )
            continue
        if c.size >= 3 and (c.distinctive or c.dominant_type) and analysis.clusters.k > 1:
            what = f"mostly '{c.dominant_type}'" if c.dominant_type else "type not yet labelled"
            traits = ", ".join(c.distinctive) if c.distinctive else "no single distinctive feature"
            recs.append(
                Recommendation(
                    "investigate",
                    0.4 + 0.3 * c.size / max(analysis.n_failures, 1),
                    f"{c.size} failures look alike ({what})",
                    f"Distinctive: {traits}. Watch the representative episodes first.",
                    {"cluster": c.id, "failure_types": c.failure_types, "purity": c.purity},
                    c.representatives,
                )
            )
    stages = {k: v for k, v in analysis.localization.stages.items() if k != "inside envelope"}
    total = sum(stages.values())
    if total >= 5:
        stage, count = max(stages.items(), key=lambda kv: kv[1])
        if count / total >= 0.5:
            recs.append(
                Recommendation(
                    "collect",
                    0.55,
                    f"{count} of {total} failures start in the {stage} third of the episode",
                    "Trajectories leave the envelope of successful runs at this point. Collect demonstrations that "
                    "cover this phase from more varied states, including recoveries.",
                    {"stages": analysis.localization.stages},
                )
            )
    return recs
