from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..measure.data import ScopeData, load_scope
from ..measure.predict import build_predictor
from ..store import Workspace, labeller_view
from ..types import Label, Scope

SHEET_FIELDS = [
    "episode_id",
    "policy",
    "task",
    "video",
    "attributes",
    "outcome",
    "failure_type",
    "failure_step",
    "notes",
]
POSITIVE = {"success", "succeeded", "pass", "passed", "1", "yes", "y", "true", "s"}
NEGATIVE = {"failure", "failed", "fail", "0", "no", "n", "false", "f"}


@dataclass
class Proposal:
    round_id: int
    method: str
    episode_ids: list[str]
    probabilities: dict[str, float]
    n_candidates: int


def uncertainty(data: ScopeData, candidates: np.ndarray) -> tuple[np.ndarray, str]:
    """Expected judge error for each candidate: the quantity labelling probability should follow.

    The variance-optimal labelling rule samples in proportion to sqrt(E[(Y - h)^2 | X]).
    """
    m = int(candidates.sum())
    if not data.judges:
        return np.ones(m), "uniform"
    pred = build_predictor(data)
    if pred.calibrated:
        h = pred.h[candidates]
        u = np.sqrt(np.clip(h * (1 - h), 1e-4, None))
        method = "active (calibrated)"
    elif data.n_labels >= 4:
        j = data.column(pred.judges[0])
        lab = data.labelled & ~np.isnan(data.passed[:, j])
        w = 1.0 / data.pi[lab]
        verdict = data.passed[lab, j]
        wrong = (verdict != data.y[lab]).astype(float)
        err = {}
        for v in (0.0, 1.0):
            sel = verdict == v
            err[v] = (float(np.sum(w[sel] * wrong[sel])) + 1) / (float(np.sum(w[sel])) + 2)
        cand_verdicts = data.passed[candidates, j]
        u = np.sqrt(np.array([err.get(float(v), 0.5) if not np.isnan(v) else 0.5 for v in cand_verdicts]))
        method = "active (error rates)"
    else:
        u = np.ones(m)
        method = "uniform"
    if len(data.judges) > 1:
        votes = data.passed[candidates]
        frac = np.nanmean(votes, axis=1)
        disagreement = np.minimum(frac, 1 - frac)
        u = np.maximum(u, np.nan_to_num(disagreement, nan=0.5))
    if np.allclose(u, u[0] if len(u) else 0):
        method = "uniform"
    return u, method


def inclusion_probabilities(u: np.ndarray, budget: int, uniform_share: float = 0.3) -> np.ndarray:
    """Probabilities summing to `budget`, capped at 1: a `uniform_share` of the budget spread evenly, the rest
    in proportion to `u`.

    The uniform part is defensive sampling: where the judge is confidently wrong, `u` is small, and
    without it those episodes would almost never be labelled, leaving their bias uncorrected.
    """
    m = len(u)
    budget = min(budget, m)
    base = budget / m
    active = u / u.sum() * budget if u.sum() > 0 else np.full(m, base)
    raw = (1 - uniform_share) * active + uniform_share * base
    capped = np.zeros(m, dtype=bool)
    p = raw
    for _ in range(m):
        free = ~capped
        if not free.any():
            p = np.ones(m)
            break
        p = np.where(capped, 1.0, raw * (budget - capped.sum()) / raw[free].sum())
        over = free & (p > 1)
        if not over.any():
            break
        capped |= over
    return np.clip(p, 1e-6, 1.0)


def systematic_sample(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Select units with exact inclusion probabilities `p` and a fixed count (sum of p, rounded)."""
    order = rng.permutation(len(p))
    cum = np.cumsum(p[order])
    total = int(round(cum[-1]))
    start = rng.random()
    points = start + np.arange(total)
    picks = np.searchsorted(cum, points, side="right")
    chosen = np.zeros(len(p), dtype=bool)
    chosen[order[np.clip(picks, 0, len(p) - 1)]] = True
    return chosen


def propose_labels(
    ws: Workspace,
    scope: Scope,
    budget: int,
    judges: list[str] | None = None,
    seed: int | None = None,
    uniform_share: float = 0.3,
) -> Proposal:
    """Choose which episodes a human should label next, and record the probabilities used."""
    data = load_scope(ws, scope, judges, require_all_judges=True)
    # Every unlabelled episode is a candidate, including ones chosen earlier and never labelled:
    # the newest round must cover its whole scope for the estimate to stay unbiased.
    candidates = ~data.labelled
    m = int(candidates.sum())
    if m == 0:
        raise ValueError(f"No unlabelled episodes left in {scope.describe()}")
    u, method = uncertainty(data, candidates)
    p = inclusion_probabilities(u, budget, uniform_share)
    chosen = systematic_sample(p, np.random.default_rng(seed))
    cand_ids = [e.id for e, c in zip(data.episodes, candidates) if c]
    round_id = ws.new_round(scope, budget, method)
    ws.record_inclusion(round_id, [(eid, float(pp), bool(ch)) for eid, pp, ch in zip(cand_ids, p, chosen)])
    picked = [eid for eid, ch in zip(cand_ids, chosen) if ch]
    return Proposal(
        round_id=round_id,
        method=method,
        episode_ids=picked,
        probabilities={eid: float(pp) for eid, pp, ch in zip(cand_ids, p, chosen) if ch},
        n_candidates=m,
    )


def write_sheet(ws: Workspace, proposal: Proposal, path: str | Path) -> Path:
    """A labelling sheet for the proposed episodes. Judge verdicts are left out so labellers are not anchored."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        writer.writeheader()
        for eid in proposal.episode_ids:
            e = ws.episode(eid)
            writer.writerow(
                {
                    "episode_id": e.id,
                    "policy": e.policy,
                    "task": e.task,
                    "video": _video_ref(e.artifacts),
                    "attributes": json.dumps(labeller_view(e.attributes), sort_keys=True),
                    "outcome": "",
                    "failure_type": "",
                    "failure_step": "",
                    "notes": "",
                }
            )
    return out


def _video_ref(artifacts: dict) -> str:
    videos = artifacts.get("videos") or {}
    if not videos:
        return str(artifacts.get("transcript", ""))
    cam, ref = sorted(videos.items())[0]
    span = ""
    if ref.get("from_s") is not None:
        span = f" [{ref['from_s']:.2f}s to {ref['to_s']:.2f}s]"
    return f"{cam}: {ref['path']}{span}"


def read_sheet(path: str | Path, labeller: str, taxonomy: dict[str, dict[str, str]] | None = None) -> list[Label]:
    """Labels from a filled-in sheet. Rows with no outcome are skipped; bad values raise with the row number."""
    labels: list[Label] = []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row_no, row in enumerate(csv.DictReader(f), start=2):
            raw = (row.get("outcome") or "").strip().lower()
            if not raw:
                continue
            if raw in POSITIVE:
                passed = True
            elif raw in NEGATIVE:
                passed = False
            else:
                raise ValueError(f"{path}, row {row_no}: outcome {raw!r} is not success or failure")
            ftype = (row.get("failure_type") or "").strip() or None
            if ftype and taxonomy and ftype not in taxonomy:
                raise ValueError(
                    f"{path}, row {row_no}: failure type {ftype!r} is not in the taxonomy {sorted(taxonomy)}"
                )
            step_raw = (row.get("failure_step") or "").strip()
            labels.append(
                Label(
                    episode_id=row["episode_id"],
                    passed=passed,
                    labeller=labeller,
                    failure_type=None if passed else ftype,
                    failure_step=int(step_raw) if step_raw else None,
                    notes=(row.get("notes") or "").strip() or None,
                )
            )
    return labels
