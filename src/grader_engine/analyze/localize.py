from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..measure.data import ScopeData
from ..store import Workspace

POINTS = 100
STAGES = (("early", 0.33), ("middle", 0.66), ("late", 1.01))


def resample(traj: np.ndarray, points: int = POINTS) -> np.ndarray:
    """Time-normalise a (T, D) trajectory to `points` steps of progress from 0 to 1."""
    traj = np.asarray(traj, dtype=float)
    if traj.ndim == 1:
        traj = traj[:, None]
    t = np.linspace(0, 1, len(traj))
    grid = np.linspace(0, 1, points)
    return np.column_stack([np.interp(grid, t, traj[:, d]) for d in range(traj.shape[1])])


@dataclass
class Envelope:
    """Where successful trajectories of one task go, per progress point and joint."""

    mean: np.ndarray
    std: np.ndarray
    n: int


def build_envelope(trajs: list[np.ndarray], floor_frac: float = 0.05) -> Envelope:
    stack = np.stack([resample(t) for t in trajs])
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    span = stack.max(axis=(0, 1)) - stack.min(axis=(0, 1))
    floor = np.maximum(span * floor_frac, 1e-6)
    return Envelope(mean=mean, std=np.maximum(std, floor), n=len(trajs))


@dataclass
class Onset:
    """Where a failed trajectory first leaves the success envelope and stays out."""

    progress: float | None
    frame: int | None
    max_z: float
    dims: list[int]
    signature: list[float] = field(default_factory=list)


def find_onset(traj: np.ndarray, env: Envelope, k: float = 3.0, run: int = 5) -> Onset:
    """The first run of `run` progress points more than `k` envelope widths out, and how it deviates.

    signature: per joint, the mean signed deviation (in envelope widths) from the onset to the end,
    which says which joints went wrong and in which direction.
    """
    r = resample(traj)
    signed = (r - env.mean) / env.std
    z = np.abs(signed)
    zmax = z.max(axis=1)
    out = zmax > k
    for i in range(len(out) - run + 1):
        if out[i : i + run].all():
            dims = list(np.argsort(-z[i])[:2])
            frame = int(round(i / (POINTS - 1) * (len(traj) - 1)))
            return Onset(
                progress=i / (POINTS - 1),
                frame=frame,
                max_z=float(zmax.max()),
                dims=[int(d) for d in dims],
                signature=[float(v) for v in signed[i:].mean(axis=0)],
            )
    return Onset(None, None, float(zmax.max()), [], [float(v) for v in signed.mean(axis=0)])


@dataclass
class Localization:
    onsets: dict[str, Onset] = field(default_factory=dict)
    envelopes: dict[str, int] = field(default_factory=dict)
    stages: dict[str, int] = field(default_factory=dict)
    by_failure_type: dict[str, float] = field(default_factory=dict)
    dim_names: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "onsets": {k: v.__dict__ for k, v in self.onsets.items()},
            "envelopes": self.envelopes,
            "stages": self.stages,
            "by_failure_type": self.by_failure_type,
            "dim_names": self.dim_names,
            "notes": self.notes,
        }


def stage_of(progress: float) -> str:
    return next(name for name, upper in STAGES if progress < upper)


def localize(ws: Workspace, data: ScopeData, h: np.ndarray, min_successes: int = 5) -> Localization:
    """Onset of failure for every failed episode with a trajectory, against its task's success envelope."""
    result = Localization()
    success = np.where(data.labelled, data.y == 1, h >= 0.9)
    failure = np.where(data.labelled, data.y == 0, h < 0.5)
    trajs = {e.id: ws.load_trajectory(e) for e in data.episodes}
    for task in sorted({e.task for e in data.episodes}):
        idx = [i for i, e in enumerate(data.episodes) if e.task == task]
        good = [t for i in idx if success[i] and (t := trajs[data.episodes[i].id]) is not None and len(t) >= 2]
        if len(good) < min_successes:
            result.notes.append(f"Task '{task}': {len(good)} successful trajectories, need {min_successes}.")
            continue
        env = build_envelope(good)
        result.envelopes[task] = env.n
        for i in idx:
            e = data.episodes[i]
            t = trajs[e.id]
            if failure[i] and t is not None and len(t) >= 2:
                result.onsets[e.id] = find_onset(t, env)
                names = (e.artifacts.get("trajectory") or {}).get("names")
                if names:
                    result.dim_names[e.id] = [names[d] for d in result.onsets[e.id].dims]
    progress = [o.progress for o in result.onsets.values() if o.progress is not None]
    for p in progress:
        result.stages[stage_of(p)] = result.stages.get(stage_of(p), 0) + 1
    never = sum(o.progress is None for o in result.onsets.values())
    if never:
        result.stages["inside envelope"] = never
    by_type: dict[str, list[float]] = {}
    for eid, o in result.onsets.items():
        lab = data.labels.get(eid)
        if lab is not None and lab.failure_type and o.progress is not None:
            by_type.setdefault(lab.failure_type, []).append(o.progress)
    result.by_failure_type = {k: float(np.median(v)) for k, v in sorted(by_type.items())}
    return result
