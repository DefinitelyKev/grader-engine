from __future__ import annotations

from dataclasses import replace

from ..store import Workspace
from ..types import NULL_PREFIX, Episode, Label, Scope

TRANSFORMS = ("truncate", "static", "task_swap")


def null_episode(parent: Episode, transform: str, decoy_task: str | None = None, fraction: float = 0.3) -> Episode:
    """An episode derived from `parent` whose correct verdict is failure by construction.

    truncate: only the first `fraction` of the episode, before the task can be finished.
    static: the first frame repeated, so nothing happens.
    task_swap: the same rollout judged against a different task.
    """
    artifacts = dict(parent.artifacts)
    if transform == "truncate":
        artifacts["null_transform"] = {"type": "truncate", "fraction": fraction}
        traj = artifacts.get("trajectory")
        n_frames = parent.features.get("n_frames")
        if traj and n_frames:
            artifacts["trajectory"] = {**traj, "end_frame": max(2, int(n_frames * fraction))}
        kind = f"{NULL_PREFIX}truncate-{fraction:g}"
    elif transform == "static":
        artifacts["null_transform"] = {"type": "static"}
        artifacts.pop("trajectory", None)
        kind = f"{NULL_PREFIX}static"
    elif transform == "task_swap":
        if not decoy_task:
            raise ValueError("task_swap needs a decoy task the rollout did not attempt")
        artifacts["null_transform"] = {"type": "task_swap"}
        artifacts["judge_task"] = decoy_task
        kind = f"{NULL_PREFIX}task_swap"
    else:
        raise ValueError(f"Unknown null transform {transform!r}; choose from {TRANSFORMS}")
    return replace(
        parent,
        id=f"{parent.id}#{kind.removeprefix(NULL_PREFIX)}",
        kind=kind,
        parent_id=parent.id,
        artifacts=artifacts,
        created_at=None,
    )


def make_null_episodes(
    ws: Workspace,
    scope: Scope,
    transforms: list[str],
    decoy_task: str | None = None,
    fraction: float = 0.3,
    only_successes: bool = True,
    limit: int | None = None,
) -> list[Episode]:
    """Create null episodes from real ones (by default, ones labelled successful) and label them failures."""
    gold = ws.gold_labels()
    parents = [e for e in ws.episodes(scope) if not only_successes or (e.id in gold and gold[e.id].passed)]
    if limit is not None and len(parents) > limit:
        # Evenly spaced, so a limited run still covers every scene rather than the first few.
        parents = [parents[i * len(parents) // limit] for i in range(limit)]
    made: list[Episode] = []
    for t in transforms:
        made.extend(null_episode(p, t, decoy_task, fraction) for p in parents)
    ws.add_episodes(made)
    ws.add_labels(
        [
            Label(e.id, False, labeller="construction", failure_type="incomplete" if "truncate" in e.kind else "other")
            for e in made
        ]
    )
    return made
