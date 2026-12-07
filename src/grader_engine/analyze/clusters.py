from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..measure.data import ScopeData
from ..stats import kmeans, silhouette, standardize
from ..types import Episode

MIN_SILHOUETTE = 0.15
MIN_PURITY = 0.6
MIN_SHARE = 0.05
MIN_LIFT = 1.5


@dataclass
class Cluster:
    """A group of failures that went wrong the same way."""

    id: int
    size: int
    episode_ids: list[str]
    representatives: list[str]
    failure_types: dict[str, int]
    dominant_type: str | None
    purity: float
    distinctive: list[str]
    profile: dict[str, float]


@dataclass
class ClusterResult:
    clusters: list[Cluster] = field(default_factory=list)
    k: int = 0
    silhouette: float = 0.0
    features: list[str] = field(default_factory=list)
    predicted_types: dict[str, tuple[str, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clusters": [c.__dict__ for c in self.clusters],
            "k": self.k,
            "silhouette": self.silhouette,
            "features": self.features,
            "predicted_types": {k: list(v) for k, v in self.predicted_types.items()},
            "notes": self.notes,
        }


def failure_mask(data: ScopeData, h: np.ndarray) -> np.ndarray:
    """Labelled failures, plus unlabelled episodes the judge signal puts below 0.5."""
    return np.where(data.labelled, data.y == 0, h < 0.5)


def _columns(rows: list[dict[str, float]]) -> tuple[np.ndarray, list[str]]:
    counts = Counter(k for r in rows for k, v in r.items() if v is not None)
    keys = sorted(k for k, c in counts.items() if c >= 0.8 * len(rows))
    if not keys:
        return np.zeros((len(rows), 0)), []
    x = np.array([[r.get(k, np.nan) for k in keys] for r in rows], dtype=float)
    means = np.nanmean(x, axis=0)
    x = np.where(np.isnan(x), means, x)
    return standardize(x), keys


def _attribute_columns(eps: list[Episode]) -> tuple[np.ndarray, list[str]]:
    keys = sorted({k for e in eps for k, v in e.attributes.items() if isinstance(v, (str, bool))})
    cols, names = [], []
    for k in keys:
        values = sorted({str(e.attributes.get(k)) for e in eps})
        if len(values) < 2:
            continue
        for v in values:
            cols.append(np.array([float(str(e.attributes.get(k)) == v) for e in eps]))
            names.append(f"{k}={v}")
    return (np.column_stack(cols) if cols else np.zeros((len(eps), 0))), names


def feature_matrix(
    eps: list[Episode], behaviour: dict[str, dict[str, float]] | None = None
) -> tuple[np.ndarray, list[str], str]:
    """What to cluster on: how each failure deviated from success if trajectories allow, else its summary features.

    Returns the standardised matrix, column names and which view was used.
    """
    behaviour = behaviour or {}
    if eps and sum(e.id in behaviour for e in eps) >= 0.8 * len(eps):
        x, names = _columns([behaviour.get(e.id, {}) for e in eps])
        if names:
            return x, names, "behaviour"
    x, names = _columns([dict(e.features) for e in eps])
    a, anames = _attribute_columns(eps)
    if a.shape[1]:
        x = np.column_stack([x, standardize(a)]) if x.shape[1] else standardize(a)
        names = names + anames
    return x, names, "features"


def _best_partition(x: np.ndarray, max_k: int, seed: int) -> tuple[float, np.ndarray]:
    """k-means with the k of best silhouette among partitions whose every group has a real share of failures."""
    n = len(x)
    min_size = max(3, int(np.ceil(MIN_SHARE * n)))
    best = (0.0, np.zeros(n, dtype=int))
    for k in range(2, min(max_k, n // min_size) + 1):
        a, _, _ = kmeans(x, k, seed=seed)
        if int(np.min(np.bincount(a, minlength=k))) < min_size:
            continue
        s = silhouette(x, a)
        if s > best[0]:
            best = (s, a)
    return best


def _over_represented(members: np.ndarray, attrs: np.ndarray, names: list[str]) -> list[str]:
    """Conditions much more common in this group than among all failures."""
    out = []
    base = attrs.mean(axis=0)
    share = attrs[members].mean(axis=0)
    for j in np.argsort(-(share - base)):
        if share[j] >= 0.5 and base[j] > 0 and share[j] / base[j] >= MIN_LIFT:
            out.append(f"{names[j]} ({share[j]:.0%} of group, {base[j]:.0%} of all failures)")
    return out[:3]


def cluster_failures(
    data: ScopeData,
    h: np.ndarray,
    behaviour: dict[str, dict[str, float]] | None = None,
    max_k: int = 6,
    seed: int = 0,
) -> ClusterResult:
    rows = failure_mask(data, h)
    eps = [e for e, r in zip(data.episodes, rows) if r]
    result = ClusterResult()
    if not eps:
        result.notes.append("No failures to cluster.")
        return result
    x, names, view = feature_matrix(eps, behaviour)
    attrs, attr_names = _attribute_columns(eps)
    result.features = names
    assign = np.zeros(len(eps), dtype=int)
    if x.shape[1] == 0:
        result.notes.append("Episodes carry no features or attributes; all failures form one group.")
    elif len(eps) < 6:
        result.notes.append(f"Only {len(eps)} failures: too few to cluster.")
    else:
        score, a = _best_partition(x, max_k, seed)
        if score >= MIN_SILHOUETTE:
            result.silhouette, assign = score, a
        else:
            result.notes.append(f"Failures do not separate into distinct groups (silhouette below {MIN_SILHOUETTE}).")
    if view == "features" and x.shape[1]:
        result.notes.append("No trajectories, so groups are by summary features and conditions, not by behaviour.")
    result.k = int(assign.max()) + 1

    for c in range(result.k):
        members = np.nonzero(assign == c)[0]
        ids = [eps[i].id for i in members]
        types = Counter(data.labels[i].failure_type or "unspecified" for i in ids if i in data.labels)
        n_typed = sum(types.values())
        dominant, top = types.most_common(1)[0] if types else (None, 0)
        purity = top / n_typed if n_typed else 0.0
        reps, profile, distinctive = ids[:3], {}, []
        if x.shape[1]:
            centre = x[members].mean(axis=0)
            order = np.argsort(((x[members] - centre) ** 2).sum(axis=1))
            reps = [ids[i] for i in order[:3]]
            top_dims = np.argsort(-np.abs(centre))[:3]
            profile = {names[d]: float(centre[d]) for d in top_dims}
            distinctive = [
                f"{names[d]} ({'high' if centre[d] > 0 else 'low'})" for d in top_dims if abs(centre[d]) >= 0.5
            ]
        if view == "behaviour" and attrs.shape[1] and result.k > 1:
            distinctive += _over_represented(members, attrs, attr_names)
        result.clusters.append(
            Cluster(
                id=c,
                size=len(ids),
                episode_ids=ids,
                representatives=reps,
                failure_types=dict(types),
                dominant_type=dominant,
                purity=purity,
                distinctive=distinctive,
                profile=profile,
            )
        )
        if dominant and n_typed >= 2 and purity >= MIN_PURITY:
            for i in ids:
                if i not in data.labels:
                    result.predicted_types[i] = (dominant, purity)
    result.clusters.sort(key=lambda c: -c.size)
    return result
