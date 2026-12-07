from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .adapters.lerobot import trajectory_features
from .store import Workspace
from .types import NULL_PREFIX, Episode, Label, Verdict

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
ONSET = {"approach_miss": 0.15, "grasp_miss": 0.35, "grasp_slip": 0.55, "placement_miss": 0.85}
TASK = "put the object in the bin"


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


@dataclass
class SimPolicy:
    name: str
    base: float
    effects: dict[str, float] = field(default_factory=dict)

    def p_success(self, attrs: dict[str, Any]) -> float:
        logit = self.base
        for cond, effect in self.effects.items():
            key, value = cond.split("=", 1)
            if str(attrs.get(key)) == value:
                logit += effect
        return _sigmoid(logit)


@dataclass
class SimJudge:
    """A judge that catches true successes with `sensitivity` and wrongly passes each failure type at its rate."""

    name: str
    sensitivity: float
    false_accept: dict[str, float]
    dark_current: float = 0.05
    score_noise: float = 1.0
    version: str = "1"
    # Extra false-accept probability under a condition, such as {"lighting=dim": 0.4}.
    condition_bias: dict[str, float] = field(default_factory=dict)

    def verdict(
        self, rng: np.random.Generator, passed: bool, failure_type: str | None, attrs: dict[str, Any] | None = None
    ) -> tuple[bool, float]:
        if passed:
            says = bool(rng.random() < self.sensitivity)
        else:
            p = self.false_accept.get(failure_type or "", 0.1)
            for cond, extra in self.condition_bias.items():
                key, value = cond.split("=", 1)
                if attrs and str(attrs.get(key)) == value:
                    p = min(1.0, p + extra)
            says = bool(rng.random() < p)
        centre = 1.8 if says else -1.8
        score = _sigmoid(centre + rng.normal(0, self.score_noise))
        return says, float(score)


DEFAULT_POLICIES = [
    SimPolicy("ckpt-a", 0.7, {"object=cylinder": -1.6, "position=far": -0.6}),
    SimPolicy("ckpt-b", 1.5, {"object=cylinder": -2.2, "position=far": -0.3}),
]
# Both judges also pass more failures in dim light: a shared blind spot no ensemble can vote away.
DEFAULT_JUDGES = [
    SimJudge(
        "vlm-a",
        0.93,
        {"grasp_slip": 0.45, "placement_miss": 0.12, "grasp_miss": 0.05, "approach_miss": 0.03},
        dark_current=0.2,
        condition_bias={"lighting=dim": 0.35},
    ),
    SimJudge(
        "vlm-b",
        0.86,
        {"grasp_slip": 0.12, "placement_miss": 0.35, "grasp_miss": 0.08, "approach_miss": 0.05},
        dark_current=0.04,
        score_noise=0.6,
        condition_bias={"lighting=dim": 0.3},
    ),
]


@dataclass
class SimTruth:
    outcomes: dict[str, dict[str, Any]]
    expected: dict[str, float]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> SimTruth:
        d = json.loads(path.read_text())
        return cls(d["outcomes"], d["expected"])


def _attributes(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "object": str(rng.choice(["cube", "brick", "cylinder"], p=[0.4, 0.35, 0.25])),
        "position": str(rng.choice(["near", "far"])),
        "lighting": str(rng.choice(["day", "dim"])),
        "start_x": round(float(rng.uniform(0, 0.3)), 4),
    }


def _failure_type(rng: np.random.Generator, attrs: dict[str, Any]) -> str:
    if attrs["object"] == "cylinder":
        return str(rng.choice(["grasp_slip", "grasp_miss", "placement_miss"], p=[0.7, 0.2, 0.1]))
    if attrs["position"] == "far":
        return str(rng.choice(["approach_miss", "grasp_miss", "placement_miss", "grasp_slip"], p=[0.4, 0.3, 0.2, 0.1]))
    return str(rng.choice(["grasp_miss", "placement_miss", "grasp_slip", "approach_miss"], p=[0.35, 0.35, 0.2, 0.1]))


def _trajectory(rng: np.random.Generator, failure: str | None, attrs: dict[str, Any]) -> tuple[np.ndarray, int | None]:
    T = int(rng.integers(150, 230))
    s = np.linspace(0, 1, T)
    reach = 30 if attrs["position"] == "near" else 45
    base = np.column_stack(
        [
            40 * np.sin(np.pi * s),
            -60 + reach * np.sin(np.pi * s),
            70 - 25 * np.sin(2 * np.pi * s),
            65 + 10 * np.cos(np.pi * s),
            -48 + 5 * np.sin(3 * np.pi * s),
            np.where((s > 0.3) & (s < 0.8), 2.0, 20.0),
        ]
    )
    traj = base + rng.normal(0, 1.0, base.shape)
    if failure is None:
        return traj, None
    onset = float(np.clip(ONSET[failure] + rng.normal(0, 0.03), 0.05, 0.95))
    i0 = int(onset * (T - 1))
    ramp = np.clip((s - onset) / 0.08, 0, 1)
    if failure == "approach_miss":
        traj[:, 0] += 35 * ramp
    elif failure == "grasp_miss":
        traj[:, 5] = np.where(s >= onset, 20.0, traj[:, 5])
        traj[:, 1] += 25 * ramp
    elif failure == "grasp_slip":
        traj[:, 5] = np.where(s >= onset, 20.0, traj[:, 5])
        traj[:, 2] -= 30 * ramp
    else:
        traj[:, 3] += 30 * ramp
    return traj, i0


def simulate(
    ws: Workspace,
    n_per_policy: int = 150,
    policies: list[SimPolicy] | None = None,
    judges: list[SimJudge] | None = None,
    seed: int = 0,
    trajectories: bool = True,
    null_per_policy: int = 20,
) -> SimTruth:
    """Fill a workspace with rollouts, judge verdicts and hidden ground truth. No labels are added."""
    rng = np.random.default_rng(seed)
    policies = policies or DEFAULT_POLICIES
    judges = judges or DEFAULT_JUDGES
    outcomes: dict[str, dict[str, Any]] = {}
    expected: dict[str, float] = {}
    episodes: list[Episode] = []
    verdicts: list[Verdict] = []
    labels: list[Label] = []
    for pol in policies:
        expected[pol.name] = float(np.mean([pol.p_success(_attributes(rng)) for _ in range(20000)]))
        for k in range(n_per_policy):
            attrs = _attributes(rng)
            passed = bool(rng.random() < pol.p_success(attrs))
            ftype = None if passed else _failure_type(rng, attrs)
            eid = f"sim/{pol.name}/ep{k:04d}"
            artifacts: dict[str, Any] = {}
            features: dict[str, float] = {}
            step = None
            if trajectories:
                traj, step = _trajectory(rng, ftype, attrs)
                artifacts["trajectory"] = ws.save_trajectory(eid, traj, 30.0, JOINTS)
                features = trajectory_features(traj, None, JOINTS, 30.0)
            episodes.append(
                Episode(eid, TASK, pol.name, source="sim", attributes=attrs, features=features, artifacts=artifacts)
            )
            outcomes[eid] = {"passed": passed, "failure_type": ftype, "failure_step": step, "policy": pol.name}
            for j in judges:
                says, score = j.verdict(rng, passed, ftype, attrs)
                verdicts.append(Verdict(eid, j.name, says, j.version, score, None if says else "other"))
        for k in range(null_per_policy):
            eid = f"sim/{pol.name}/null{k:03d}"
            episodes.append(
                Episode(eid, TASK, pol.name, kind=f"{NULL_PREFIX}static", source="sim", attributes=_attributes(rng))
            )
            labels.append(Label(eid, False, labeller="construction", failure_type="other"))
            for j in judges:
                says = bool(rng.random() < j.dark_current)
                verdicts.append(Verdict(eid, j.name, says, j.version, 0.8 if says else 0.1))
    ws.add_episodes(episodes)
    ws.add_verdicts(verdicts)
    ws.add_labels(labels)
    truth = SimTruth(outcomes, expected)
    truth.save(ws.root / "truth.json")
    return truth


def oracle_labels(truth: SimTruth, episode_ids: list[str], labeller: str = "oracle") -> list[Label]:
    """Labels a perfect human would give, from the simulator's hidden truth."""
    out = []
    for eid in episode_ids:
        o = truth.outcomes[eid]
        out.append(Label(eid, o["passed"], labeller, o["failure_type"], o["failure_step"]))
    return out


def fill_sheet(truth: SimTruth, sheet: Path) -> int:
    """Fill a labelling sheet's outcome columns from the hidden truth, as a stand-in for a human."""
    rows = list(csv.DictReader(sheet.open(newline="", encoding="utf-8")))
    for r in rows:
        o = truth.outcomes[r["episode_id"]]
        r["outcome"] = "success" if o["passed"] else "failure"
        r["failure_type"] = o["failure_type"] or ""
        r["failure_step"] = "" if o["failure_step"] is None else str(o["failure_step"])
    with sheet.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)
