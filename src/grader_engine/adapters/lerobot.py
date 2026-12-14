from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..store import AUDITED_OUTCOME, DATASET_LABELLER, Workspace
from ..types import Episode, Label

STATE_KEY = "observation.state"
ACTION_KEY = "action"
SUCCESS_KEYS = ("next.success", "success", "is_episode_successful")


@dataclass
class ImportResult:
    dataset: str
    version: str
    n_episodes: int
    n_labels: int
    episode_ids: list[str]
    warnings: list[str] = field(default_factory=list)


def resolve_dataset(source: str, cache_dir: Path, download: bool = True) -> Path:
    """A local LeRobot dataset folder, downloading `org/name` from the Hugging Face Hub if needed."""
    local = Path(source)
    if (local / "meta" / "info.json").exists():
        return local
    if not download or "/" not in source:
        raise FileNotFoundError(f"{source} is not a LeRobot dataset folder (no meta/info.json)")
    from huggingface_hub import snapshot_download

    target = cache_dir / source.replace("/", "__")
    return Path(snapshot_download(source, repo_type="dataset", local_dir=target))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tasks(root: Path) -> dict[int, str]:
    if (root / "meta" / "tasks.parquet").exists():
        table = pq.read_table(root / "meta" / "tasks.parquet").to_pylist()
        out = {}
        for row in table:
            text = row.get("task")
            if text is None:
                text = next(v for k, v in row.items() if k != "task_index" and isinstance(v, str))
            out[int(row["task_index"])] = str(text)
        return out
    return {int(r["task_index"]): str(r["task"]) for r in _read_jsonl(root / "meta" / "tasks.jsonl")}


def _episode_meta(root: Path) -> list[dict[str, Any]]:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if files:
        rows: list[dict[str, Any]] = []
        for f in files:
            cols = [c for c in pq.read_schema(f).names if not c.startswith("stats/")]
            rows.extend(pq.read_table(f, columns=cols).to_pylist())
        return sorted(rows, key=lambda r: int(r["episode_index"]))
    return sorted(_read_jsonl(root / "meta" / "episodes.jsonl"), key=lambda r: int(r["episode_index"]))


def _frames(root: Path, info: dict[str, Any], meta: list[dict[str, Any]], v3: bool) -> dict[int, dict[str, np.ndarray]]:
    wanted = {"episode_index", "frame_index", "task_index", "timestamp", STATE_KEY, ACTION_KEY, *SUCCESS_KEYS}
    if v3:
        files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    else:
        size = int(info.get("chunks_size", 1000))
        template = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        files = [
            root / template.format(episode_chunk=int(m["episode_index"]) // size, episode_index=int(m["episode_index"]))
            for m in meta
        ]
    by_ep: dict[int, dict[str, list[np.ndarray]]] = {}
    for f in files:
        if not f.exists():
            continue
        cols = [c for c in pq.read_schema(f).names if c in wanted]
        table = pq.read_table(f, columns=cols)
        idx = table.column("episode_index").to_numpy()
        for c in cols:
            col = table.column(c)
            if c in (STATE_KEY, ACTION_KEY):
                arr = np.array(col.to_pylist(), dtype=float)
            elif pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type):
                # Scalar features stored as one-element lists, as in DROID.
                arr = np.array([v[0] if v else None for v in col.to_pylist()])
            else:
                arr = col.to_numpy()
            for ep in np.unique(idx):
                by_ep.setdefault(int(ep), {}).setdefault(c, []).append(arr[idx == ep])
    out: dict[int, dict[str, np.ndarray]] = {}
    for ep, cols_ in by_ep.items():
        merged = {c: np.concatenate(parts) for c, parts in cols_.items()}
        order = np.argsort(merged["frame_index"]) if "frame_index" in merged else slice(None)
        out[ep] = {c: v[order] for c, v in merged.items()}
    return out


def _videos(root: Path, info: dict[str, Any], m: dict[str, Any], v3: bool, n_frames: int) -> dict[str, Any]:
    keys = [k for k, f in info.get("features", {}).items() if f.get("dtype") == "video"]
    fps = float(info.get("fps", 30))
    out: dict[str, Any] = {}
    for key in keys:
        if v3:
            chunk = m.get(f"videos/{key}/chunk_index")
            file_ = m.get(f"videos/{key}/file_index")
            if chunk is None or file_ is None:
                continue
            rel = info["video_path"].format(video_key=key, chunk_index=int(chunk), file_index=int(file_))
            span = (float(m[f"videos/{key}/from_timestamp"]), float(m[f"videos/{key}/to_timestamp"]))
        else:
            ep = int(m["episode_index"])
            template = info.get(
                "video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            )
            rel = template.format(
                episode_chunk=ep // int(info.get("chunks_size", 1000)), video_key=key, episode_index=ep
            )
            span = (0.0, n_frames / fps)
        path = root / rel
        if path.exists():
            out[key] = {"path": str(path.resolve()), "from_s": span[0], "to_s": span[1]}
    return out


def trajectory_features(
    states: np.ndarray, actions: np.ndarray | None, names: list[str] | None, fps: float
) -> dict[str, float]:
    """Numeric summaries of a joint-state trajectory used for clustering failures."""
    feats: dict[str, float] = {"duration_s": len(states) / fps, "n_frames": float(len(states))}
    if len(states) < 2:
        return feats
    deltas = np.abs(np.diff(states, axis=0))
    feats["joint_travel"] = float(deltas.sum())
    feats["max_joint_speed"] = float(deltas.max() * fps)
    idle = (deltas.max(axis=1) * fps) < 0.5
    feats["idle_fraction"] = float(idle.mean())
    if actions is not None and actions.shape == states.shape:
        feats["tracking_error"] = float(np.abs(actions - states).mean())
    if names:
        grip = [i for i, n in enumerate(names) if "gripper" in n.lower()]
        if grip:
            g = states[:, grip[0]]
            mid = (g.max() + g.min()) / 2
            closing = (g[:-1] >= mid) & (g[1:] < mid)
            feats["gripper_closures"] = float(closing.sum())
            feats["final_gripper"] = float(g[-1])
            feats["gripper_range"] = float(g.max() - g.min())
    return feats


def import_lerobot(
    ws: Workspace,
    source: str,
    policy: str,
    *,
    name: str | None = None,
    attributes: dict[str, dict[str, Any]] | None = None,
    episodes: list[int] | None = None,
    outcome: str | None = None,
    task: str | None = None,
    common: dict[str, Any] | None = None,
    download: bool = True,
    system: str = "robot",
    audit_labels: bool = False,
) -> ImportResult:
    """Import a LeRobot dataset (v2.x or v3.0) of rollouts as episodes of `policy`.

    attributes: per episode index (as a string), conditions to slice on, such as start position or object.
    outcome: "success" or "failure" labels every episode that way, for datasets recorded as one or the other
        (curated demonstrations, or a set of failures). A per-frame success flag in the data wins over it.
    task: the task to show judges instead of the dataset's own, for task strings that give the outcome away.
    common: conditions shared by every episode, such as the setup, merged under the per-episode ones.
    audit_labels: keep the dataset's own outcome as the attribute `dataset_outcome` instead of a label, so the
        dataset's labels are what gets measured rather than taken as truth.
    """
    if outcome not in (None, "success", "failure"):
        raise ValueError(f"outcome must be 'success' or 'failure', not {outcome!r}")
    root = resolve_dataset(source, ws.root / "datasets", download)
    info = json.loads((root / "meta" / "info.json").read_text())
    version = str(info.get("codebase_version", "unknown"))
    v3 = version.startswith("v3")
    fps = float(info.get("fps", 30))
    dataset = name or (source if "/" in source and not Path(source).exists() else root.name)
    names = (info.get("features", {}).get(STATE_KEY) or {}).get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    tasks = _tasks(root)
    meta = _episode_meta(root)
    if episodes is not None:
        keep = set(episodes)
        meta = [m for m in meta if int(m["episode_index"]) in keep]
    frames = _frames(root, info, meta, v3)
    attributes = attributes or {}
    eps: list[Episode] = []
    labels: list[Label] = []
    warnings: list[str] = []
    for m in meta:
        idx = int(m["episode_index"])
        f = frames.get(idx)
        if f is None or STATE_KEY not in f:
            warnings.append(f"Episode {idx}: no frames with {STATE_KEY}; skipped.")
            continue
        eid = f"{dataset}/ep{idx:04d}"
        states = f[STATE_KEY]
        actions = f.get(ACTION_KEY)
        task_list = m.get("tasks") or []
        if task is not None:
            ep_task = task
        elif task_list:
            ep_task = str(task_list[0])
        elif "task_index" in f:
            ep_task = tasks.get(int(f["task_index"][0]), "")
        else:
            ep_task = next(iter(tasks.values()), "")
        traj_ref = ws.save_trajectory(eid, states, fps, names)
        succ_key = next((k for k in SUCCESS_KEYS if k in f), None)
        claimed = bool(np.any(f[succ_key])) if succ_key is not None else None
        if claimed is None and outcome is not None:
            claimed = outcome == "success"
        audit_attr = (
            {AUDITED_OUTCOME: "success" if claimed else "failure"} if audit_labels and claimed is not None else {}
        )
        eps.append(
            Episode(
                id=eid,
                task=ep_task,
                policy=policy,
                system=system,
                source=f"lerobot:{dataset}",
                attributes={**(common or {}), **attributes.get(str(idx), {}), **audit_attr},
                features=trajectory_features(states, actions, names, fps),
                artifacts={
                    "dataset": dataset,
                    "episode_index": idx,
                    "fps": fps,
                    "videos": _videos(root, info, m, v3, len(states)),
                    "trajectory": traj_ref,
                },
            )
        )
        if audit_labels:
            continue
        if succ_key is not None:
            labels.append(Label(eid, bool(claimed), labeller=DATASET_LABELLER))
        elif outcome is not None:
            labels.append(Label(eid, outcome == "success", labeller=DATASET_LABELLER, notes=f"{outcome} by provenance"))
    ws.add_episodes(eps)
    ws.add_labels(labels)
    return ImportResult(dataset, version, len(eps), len(labels), [e.id for e in eps], warnings)
