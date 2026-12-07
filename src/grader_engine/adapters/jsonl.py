from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..store import Workspace
from ..types import REAL, Episode, Label, Scope, Verdict


def _episode(row: dict[str, Any], default_system: str) -> Episode:
    missing = [k for k in ("id", "task", "policy") if not row.get(k)]
    if missing:
        raise ValueError(f"Episode row is missing {missing}: {str(row)[:120]}")
    return Episode(
        id=str(row["id"]),
        task=str(row["task"]),
        policy=str(row["policy"]),
        system=str(row.get("system", default_system)),
        kind=str(row.get("kind", REAL)),
        parent_id=row.get("parent_id"),
        source=row.get("source"),
        attributes=dict(row.get("attributes") or {}),
        features={k: float(v) for k, v in (row.get("features") or {}).items()},
        artifacts=dict(row.get("artifacts") or {}),
    )


def _verdict(eid: str, v: dict[str, Any]) -> Verdict:
    if "judge" not in v or "passed" not in v:
        raise ValueError(f"Verdict for {eid} needs 'judge' and 'passed'")
    score = v.get("score")
    if score is not None and not 0 <= float(score) <= 1:
        raise ValueError(f"Verdict for {eid}: score {score} is outside [0, 1]")
    return Verdict(
        episode_id=eid,
        judge=str(v["judge"]),
        version=str(v.get("version", "1")),
        passed=bool(v["passed"]),
        score=None if score is None else float(score),
        failure_type=v.get("failure_type"),
        rationale=v.get("rationale"),
        cost_usd=v.get("cost_usd"),
        latency_s=v.get("latency_s"),
    )


def _label(eid: str, lb: dict[str, Any]) -> Label:
    if "passed" not in lb:
        raise ValueError(f"Label for {eid} needs 'passed'")
    return Label(
        episode_id=eid,
        passed=bool(lb["passed"]),
        labeller=str(lb.get("labeller", "human")),
        failure_type=lb.get("failure_type"),
        failure_step=lb.get("failure_step"),
        notes=lb.get("notes"),
        adjudicated=bool(lb.get("adjudicated", False)),
    )


def import_jsonl(ws: Workspace, path: str | Path, system: str = "agent") -> dict[str, int]:
    """Import episodes, with optional inline verdicts, labels and trajectories, one JSON object per line.

    Lines with only `episode_id` plus `judge`/`passed` (a verdict) or `labeller`/`passed` (a label)
    attach to episodes imported earlier, so judge outputs can be imported from their own files.
    """
    episodes: list[Episode] = []
    verdicts: list[Verdict] = []
    labels: list[Label] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if "id" not in row and "episode_id" in row:
                eid = str(row["episode_id"])
                if "judge" in row:
                    verdicts.append(_verdict(eid, row))
                else:
                    labels.append(_label(eid, row))
                continue
            ep = _episode(row, system)
            if "trajectory" in row:
                traj = np.asarray(row["trajectory"], dtype=float)
                ep.artifacts["trajectory"] = ws.save_trajectory(
                    ep.id, traj, float(row.get("fps", 1.0)), row.get("trajectory_names")
                )
            episodes.append(ep)
            verdicts.extend(_verdict(ep.id, v) for v in row.get("verdicts") or [])
            labels.extend(_label(ep.id, lb) for lb in row.get("labels") or [])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}, line {line_no}: {exc}") from exc
    ws.add_episodes(episodes)
    ws.add_verdicts(verdicts)
    ws.add_labels(labels)
    return {"episodes": len(episodes), "verdicts": len(verdicts), "labels": len(labels)}


def export_jsonl(ws: Workspace, path: str | Path) -> int:
    """Write every episode with its verdicts and labels in the format `import_jsonl` reads."""
    verdicts: dict[str, list[dict[str, Any]]] = {}
    for v in ws.verdicts():
        d = asdict(v)
        d.pop("episode_id")
        verdicts.setdefault(v.episode_id, []).append(d)
    labels: dict[str, list[dict[str, Any]]] = {}
    for lb in ws.labels():
        d = asdict(lb)
        d.pop("episode_id")
        labels.setdefault(lb.episode_id, []).append(d)
    episodes = ws.episodes(Scope(kind="any"))
    with Path(path).open("w", encoding="utf-8") as f:
        for e in episodes:
            row = asdict(e)
            row["verdicts"] = verdicts.get(e.id, [])
            row["labels"] = labels.get(e.id, [])
            f.write(json.dumps(row) + "\n")
    return len(episodes)
