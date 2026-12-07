from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..measure.data import load_scope
from ..measure.predict import build_predictor
from ..store import Workspace
from ..types import Scope
from .clusters import Cluster, ClusterResult, cluster_failures, failure_mask
from .localize import Localization, Onset, build_envelope, find_onset, localize, resample
from .slices import Condition, Slice, candidate_conditions, find_slices, slice_estimate


@dataclass
class Analysis:
    """Where, how and when a policy fails in one scope."""

    scope: Scope
    predictor: str
    n_failures: int
    taxonomy: dict[str, int]
    slices: list[Slice]
    clusters: ClusterResult
    localization: Localization

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope.__dict__,
            "predictor": self.predictor,
            "n_failures": self.n_failures,
            "taxonomy": self.taxonomy,
            "slices": [s.to_dict() for s in self.slices],
            "clusters": self.clusters.to_dict(),
            "localization": self.localization.to_dict(),
        }


def analyze(ws: Workspace, scope: Scope, judges: list[str] | None = None) -> Analysis:
    data = load_scope(ws, scope, judges, require_all_judges=True)
    if not data.episodes:
        raise ValueError(f"No episodes with verdicts for {scope.describe()}")
    pred = build_predictor(data)
    loc = localize(ws, data, pred.h)
    names = {e.id: (e.artifacts.get("trajectory") or {}).get("names") for e in data.episodes}
    behaviour: dict[str, dict[str, float]] = {}
    for eid, o in loc.onsets.items():
        joint = names.get(eid) or [f"dim{d}" for d in range(len(o.signature))]
        behaviour[eid] = {f"deviation {joint[d]}": v for d, v in enumerate(o.signature)}
        behaviour[eid]["onset"] = 1.0 if o.progress is None else o.progress
    clusters = cluster_failures(data, pred.h, behaviour=behaviour)
    taxonomy: dict[str, int] = {}
    for lb in data.labels.values():
        if not lb.passed:
            key = lb.failure_type or "unspecified"
            taxonomy[key] = taxonomy.get(key, 0) + 1
    return Analysis(
        scope=scope,
        predictor=pred.name,
        n_failures=int(failure_mask(data, pred.h).sum()),
        taxonomy=dict(sorted(taxonomy.items(), key=lambda kv: -kv[1])),
        slices=find_slices(data, pred.h),
        clusters=clusters,
        localization=loc,
    )


__all__ = [
    "Analysis",
    "Cluster",
    "ClusterResult",
    "Condition",
    "candidate_conditions",
    "slice_estimate",
    "Localization",
    "Onset",
    "Slice",
    "analyze",
    "build_envelope",
    "cluster_failures",
    "failure_mask",
    "find_onset",
    "find_slices",
    "localize",
    "resample",
]
