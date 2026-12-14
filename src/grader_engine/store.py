from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .types import REAL, Episode, Label, Scope, Verdict

SCHEMA_VERSION = "1"
DB_NAME = "engine.db"
DATASET_LABELLER = "dataset"
# The outcome a dataset claims, kept as an attribute when that claim is what is being audited.
AUDITED_OUTCOME = "dataset_outcome"


def labeller_view(attributes: dict[str, Any]) -> dict[str, Any]:
    """Attributes safe to show a labeller: everything but the outcome under audit, which would anchor them."""
    return {k: v for k, v in attributes.items() if k != AUDITED_OUTCOME}


DEFAULT_TAXONOMY: dict[str, dict[str, str]] = {
    "approach_miss": {"stage": "approach", "description": "Never reached the object"},
    "grasp_miss": {"stage": "grasp", "description": "Closed the gripper without holding the object"},
    "grasp_slip": {"stage": "transport", "description": "Held the object, then lost it"},
    "placement_miss": {"stage": "place", "description": "Released the object outside the target"},
    "collision": {"stage": "any", "description": "Hit the scene hard enough to disturb it"},
    "stall": {"stage": "any", "description": "Stopped moving or oscillated until timeout"},
    "wrong_object": {"stage": "approach", "description": "Manipulated the wrong object"},
    "incomplete": {"stage": "any", "description": "The episode ended before the task was done"},
    "other": {"stage": "any", "description": "Anything else; describe in notes"},
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    policy TEXT NOT NULL,
    system TEXT NOT NULL,
    kind TEXT NOT NULL,
    parent_id TEXT,
    source TEXT,
    attributes TEXT NOT NULL,
    features TEXT NOT NULL,
    artifacts TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS episodes_scope ON episodes (policy, task, kind);
CREATE TABLE IF NOT EXISTS verdicts (
    episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    judge TEXT NOT NULL,
    version TEXT NOT NULL,
    passed INTEGER NOT NULL,
    score REAL,
    failure_type TEXT,
    rationale TEXT,
    cost_usd REAL,
    latency_s REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (episode_id, judge, version)
);
CREATE TABLE IF NOT EXISTS labels (
    episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    labeller TEXT NOT NULL,
    passed INTEGER NOT NULL,
    failure_type TEXT,
    failure_step INTEGER,
    notes TEXT,
    adjudicated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (episode_id, labeller)
);
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    budget INTEGER NOT NULL,
    method TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inclusion (
    round_id INTEGER NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
    episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    pi REAL NOT NULL,
    selected INTEGER NOT NULL,
    PRIMARY KEY (round_id, episode_id)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(episode_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", episode_id)[:80]
    digest = hashlib.sha1(episode_id.encode()).hexdigest()[:10]
    return f"{stem}-{digest}"


class Workspace:
    """A local evaluation workspace: one SQLite file plus trajectory arrays."""

    def __init__(self, root: Path, conn: sqlite3.Connection):
        self.root = root
        self.conn = conn

    @classmethod
    def create(cls, root: str | Path) -> Workspace:
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        ws = cls._connect(path)
        if ws.get_meta("schema_version") is None:
            ws.set_meta("schema_version", SCHEMA_VERSION)
            ws.set_meta("taxonomy", json.dumps(DEFAULT_TAXONOMY))
        return ws

    @classmethod
    def open(cls, root: str | Path) -> Workspace:
        path = Path(root)
        if not (path / DB_NAME).exists():
            raise FileNotFoundError(f"No workspace at {path}. Run `grader-engine --ws {path} init` first.")
        return cls._connect(path)

    @classmethod
    def _connect(cls, path: Path) -> Workspace:
        conn = sqlite3.connect(path / DB_NAME)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(_SCHEMA)
        return cls(path, conn)

    def close(self) -> None:
        self.conn.close()

    # meta

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    @property
    def taxonomy(self) -> dict[str, dict[str, str]]:
        raw = self.get_meta("taxonomy")
        return json.loads(raw) if raw else dict(DEFAULT_TAXONOMY)

    def set_taxonomy(self, taxonomy: dict[str, dict[str, str]]) -> None:
        self.set_meta("taxonomy", json.dumps(taxonomy))

    # episodes

    def add_episodes(self, episodes: Iterable[Episode]) -> int:
        rows = [
            (
                e.id,
                e.task,
                e.policy,
                e.system,
                e.kind,
                e.parent_id,
                e.source,
                json.dumps(e.attributes, sort_keys=True),
                json.dumps(e.features, sort_keys=True),
                json.dumps(e.artifacts, sort_keys=True),
                e.created_at or now(),
            )
            for e in episodes
        ]
        with self.conn:
            self.conn.executemany(
                """INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET task = excluded.task, policy = excluded.policy,
                system = excluded.system, kind = excluded.kind, parent_id = excluded.parent_id,
                source = excluded.source, attributes = excluded.attributes, features = excluded.features,
                artifacts = excluded.artifacts""",
                rows,
            )
        return len(rows)

    @staticmethod
    def _episode(row: sqlite3.Row) -> Episode:
        return Episode(
            id=row["id"],
            task=row["task"],
            policy=row["policy"],
            system=row["system"],
            kind=row["kind"],
            parent_id=row["parent_id"],
            source=row["source"],
            attributes=json.loads(row["attributes"]),
            features=json.loads(row["features"]),
            artifacts=json.loads(row["artifacts"]),
            created_at=row["created_at"],
        )

    def episodes(self, scope: Scope | None = None) -> list[Episode]:
        scope = scope or Scope()
        sql = "SELECT * FROM episodes WHERE 1 = 1"
        args: list[Any] = []
        if scope.policy is not None:
            sql += " AND policy = ?"
            args.append(scope.policy)
        if scope.task is not None:
            sql += " AND task = ?"
            args.append(scope.task)
        if scope.kind == "null":
            sql += " AND kind LIKE 'null:%'"
        elif scope.kind != "any":
            sql += " AND kind = ?"
            args.append(scope.kind)
        sql += " ORDER BY id"
        return [self._episode(r) for r in self.conn.execute(sql, args)]

    def episode(self, episode_id: str) -> Episode:
        row = self.conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
        if row is None:
            raise KeyError(f"No episode {episode_id!r}")
        return self._episode(row)

    def policies(self) -> list[str]:
        sql = "SELECT DISTINCT policy FROM episodes WHERE kind = ? ORDER BY policy"
        return [r[0] for r in self.conn.execute(sql, (REAL,))]

    def tasks(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT task FROM episodes ORDER BY task")]

    # trajectories

    def save_trajectory(
        self, episode_id: str, states: np.ndarray, fps: float, names: Sequence[str] | None = None
    ) -> dict[str, Any]:
        folder = self.root / "trajectories"
        folder.mkdir(exist_ok=True)
        rel = f"trajectories/{_safe_name(episode_id)}.npy"
        np.save(self.root / rel, np.asarray(states, dtype=np.float32))
        return {"path": rel, "fps": float(fps), "names": list(names) if names else None}

    def load_trajectory(self, episode: Episode) -> np.ndarray | None:
        ref = episode.artifacts.get("trajectory")
        if not ref:
            return None
        path = self.root / ref["path"]
        if not path.exists():
            return None
        arr = np.load(path)
        end = ref.get("end_frame")
        return arr[:end] if end is not None else arr

    # verdicts

    def add_verdicts(self, verdicts: Iterable[Verdict]) -> int:
        rows = [
            (
                v.episode_id,
                v.judge,
                v.version,
                int(bool(v.passed)),
                v.score,
                v.failure_type,
                v.rationale,
                v.cost_usd,
                v.latency_s,
                v.created_at or now(),
            )
            for v in verdicts
        ]
        with self.conn:
            self.conn.executemany(
                """INSERT INTO verdicts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id, judge, version) DO UPDATE SET passed = excluded.passed,
                score = excluded.score, failure_type = excluded.failure_type, rationale = excluded.rationale,
                cost_usd = excluded.cost_usd, latency_s = excluded.latency_s, created_at = excluded.created_at""",
                rows,
            )
        return len(rows)

    def verdicts(self, judge: str | None = None, version: str | None = None) -> list[Verdict]:
        sql = "SELECT * FROM verdicts WHERE 1 = 1"
        args: list[Any] = []
        if judge is not None:
            sql += " AND judge = ?"
            args.append(judge)
        if version is not None:
            sql += " AND version = ?"
            args.append(version)
        return [
            Verdict(
                episode_id=r["episode_id"],
                judge=r["judge"],
                version=r["version"],
                passed=bool(r["passed"]),
                score=r["score"],
                failure_type=r["failure_type"],
                rationale=r["rationale"],
                cost_usd=r["cost_usd"],
                latency_s=r["latency_s"],
                created_at=r["created_at"],
            )
            for r in self.conn.execute(sql + " ORDER BY episode_id", args)
        ]

    def judges(self) -> list[dict[str, Any]]:
        """Every judge and version with its verdict count, newest version last."""
        sql = """SELECT judge, version, COUNT(*) AS n, MAX(created_at) AS last FROM verdicts
                 GROUP BY judge, version ORDER BY judge, last, version"""
        return [dict(r) for r in self.conn.execute(sql)]

    def latest_version(self, judge: str) -> str:
        versions = [j["version"] for j in self.judges() if j["judge"] == judge]
        if not versions:
            raise KeyError(f"No verdicts from judge {judge!r}")
        return str(versions[-1])

    # labels

    def add_labels(self, labels: Iterable[Label]) -> int:
        rows = [
            (
                lb.episode_id,
                lb.labeller,
                int(bool(lb.passed)),
                lb.failure_type,
                lb.failure_step,
                lb.notes,
                int(lb.adjudicated),
                lb.created_at or now(),
            )
            for lb in labels
        ]
        with self.conn:
            self.conn.executemany(
                """INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(episode_id, labeller) DO UPDATE SET passed = excluded.passed,
                failure_type = excluded.failure_type, failure_step = excluded.failure_step,
                notes = excluded.notes, adjudicated = excluded.adjudicated, created_at = excluded.created_at""",
                rows,
            )
        return len(rows)

    def labels(self) -> list[Label]:
        return [
            Label(
                episode_id=r["episode_id"],
                labeller=r["labeller"],
                passed=bool(r["passed"]),
                failure_type=r["failure_type"],
                failure_step=r["failure_step"],
                notes=r["notes"],
                adjudicated=bool(r["adjudicated"]),
                created_at=r["created_at"],
            )
            for r in self.conn.execute("SELECT * FROM labels ORDER BY episode_id, created_at, labeller")
        ]

    def gold_labels(self) -> dict[str, Label]:
        """One label per episode: an adjudicated label wins, else the majority, ties to the earliest.

        A label that came with the dataset counts only when nobody has labelled the episode by hand: someone who
        watched it outranks a flag or a guess from which set it was recorded into.
        """
        by_episode: dict[str, list[Label]] = {}
        for lb in self.labels():
            by_episode.setdefault(lb.episode_id, []).append(lb)
        gold: dict[str, Label] = {}
        for eid, group in by_episode.items():
            if any(lb.labeller != DATASET_LABELLER for lb in group):
                group = [lb for lb in group if lb.labeller != DATASET_LABELLER]
            adjudicated = [lb for lb in group if lb.adjudicated]
            if adjudicated:
                gold[eid] = adjudicated[-1]
                continue
            passes = sum(lb.passed for lb in group)
            fails = len(group) - passes
            if passes == fails:
                gold[eid] = group[0]
            else:
                majority = passes > fails
                gold[eid] = next(lb for lb in group if lb.passed == majority)
        return gold

    # labelling rounds

    def new_round(self, scope: Scope, budget: int, method: str) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO rounds (scope, budget, method, created_at) VALUES (?, ?, ?, ?)",
                (json.dumps(scope.__dict__), budget, method, now()),
            )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def record_inclusion(self, round_id: int, rows: Iterable[tuple[str, float, bool]]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO inclusion VALUES (?, ?, ?, ?)",
                [(round_id, eid, float(pi), int(sel)) for eid, pi, sel in rows],
            )

    def inclusion(self) -> dict[str, list[tuple[int, float, bool]]]:
        """Per episode, every labelling round it was a candidate in: (round, probability, selected)."""
        out: dict[str, list[tuple[int, float, bool]]] = {}
        for r in self.conn.execute("SELECT * FROM inclusion ORDER BY round_id"):
            out.setdefault(r["episode_id"], []).append((r["round_id"], r["pi"], bool(r["selected"])))
        return out

    def round_selection(self, round_id: int) -> list[str]:
        """The episodes a labelling round chose, in the order they were recorded."""
        rows = self.conn.execute(
            "SELECT episode_id FROM inclusion WHERE round_id = ? AND selected = 1 ORDER BY rowid", (round_id,)
        ).fetchall()
        return [r["episode_id"] for r in rows]

    def rounds(self) -> list[tuple[int, Scope]]:
        """Every labelling round, oldest first, with the scope it sampled from."""
        rows = self.conn.execute("SELECT id, scope FROM rounds ORDER BY id").fetchall()
        return [(int(r["id"]), Scope(**json.loads(r["scope"]))) for r in rows]
