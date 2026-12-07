from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..store import Workspace
from ..types import Episode, Verdict


@dataclass
class JudgeResult:
    passed: bool
    score: float | None = None
    failure_type: str | None = None
    rationale: str | None = None
    cost_usd: float | None = None
    latency_s: float | None = None


class Judge(Protocol):
    """A judge works in two steps so calls can run in parallel: `prepare` reads the workspace (on the
    caller's thread, since the workspace's SQLite connection belongs to it) and `run` makes the call."""

    name: str
    version: str

    def prepare(self, ws: Workspace, episode: Episode) -> Any: ...

    def run(self, prepared: Any) -> JudgeResult: ...


@dataclass
class RunSummary:
    judged: int = 0
    skipped: int = 0
    errors: dict[str, str] = field(default_factory=dict)


def run_judge(
    ws: Workspace,
    judge: Judge,
    episodes: Iterable[Episode],
    skip_existing: bool = True,
    workers: int = 1,
    on_result: Callable[[Episode, JudgeResult | None, str | None], None] | None = None,
) -> RunSummary:
    """Judge episodes and store each verdict as soon as it arrives. A failed call is recorded, not fatal."""
    done = {v.episode_id for v in ws.verdicts(judge=judge.name, version=judge.version)} if skip_existing else set()
    requested = list(episodes)
    todo = [e for e in requested if e.id not in done]
    summary = RunSummary(skipped=len(requested) - len(todo))

    def one(e: Episode, prepared: Any) -> tuple[Episode, JudgeResult | None, str | None]:
        try:
            return e, judge.run(prepared), None
        except Exception as exc:  # an external judge's failure is data about that episode, not a crash
            return e, None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = []
        for e in todo:
            try:
                futures.append(pool.submit(one, e, judge.prepare(ws, e)))
            except (OSError, ValueError) as exc:  # unreadable video or transcript: skip this episode
                summary.errors[e.id] = f"{type(exc).__name__}: {exc}"
                if on_result:
                    on_result(e, None, summary.errors[e.id])
        for fut in as_completed(futures):
            e, res, err = fut.result()
            if res is not None:
                ws.add_verdicts(
                    [
                        Verdict(
                            episode_id=e.id,
                            judge=judge.name,
                            version=judge.version,
                            passed=res.passed,
                            score=res.score,
                            failure_type=res.failure_type,
                            rationale=res.rationale,
                            cost_usd=res.cost_usd,
                            latency_s=res.latency_s,
                        )
                    ]
                )
                summary.judged += 1
            else:
                summary.errors[e.id] = err or "unknown error"
            if on_result:
                on_result(e, res, err)
    return summary


def parse_verdict(text: str) -> JudgeResult:
    """A verdict from a judge's output: a JSON object, Claude Code's JSON wrapper, or JSON inside prose."""
    text = text.strip()
    obj: Any = None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = _last_json_object(text)
    cost = None
    if isinstance(obj, list):
        results = [o for o in obj if isinstance(o, dict) and o.get("type") == "result"]
        obj = results[-1] if results else None
    if isinstance(obj, dict) and obj.get("type") == "result":
        if obj.get("is_error"):
            raise ValueError(f"Judge returned an error: {str(obj.get('result'))[:200]}")
        cost = obj.get("total_cost_usd")
        inner = obj.get("structured_output")
        obj = inner if isinstance(inner, dict) else _last_json_object(str(obj.get("result", "")))
    if not isinstance(obj, dict):
        raise ValueError(f"No JSON verdict in judge output: {text[:200]!r}")
    passed = obj.get("passed", obj.get("success"))
    if not isinstance(passed, bool):
        raise ValueError(f"Verdict needs a boolean 'passed' or 'success': {obj}")
    score = obj.get("score", obj.get("confidence_success"))
    if score is not None:
        score = float(score)
        if not 0 <= score <= 1:
            raise ValueError(f"Score {score} is outside [0, 1]")
    ftype = obj.get("failure_type") or None
    return JudgeResult(
        passed=passed,
        score=score,
        failure_type=None if passed else ftype,
        rationale=obj.get("rationale"),
        cost_usd=float(cost) if cost is not None else None,
    )


def _last_json_object(text: str) -> Any:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidates = fenced or re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for chunk in reversed(candidates):
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            continue
    return None
