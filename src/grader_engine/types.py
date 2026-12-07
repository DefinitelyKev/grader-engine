from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

REAL = "real"
NULL_PREFIX = "null:"


@dataclass
class Episode:
    """One rollout or run of a policy on a task."""

    id: str
    task: str
    policy: str
    system: str = "robot"
    kind: str = REAL
    parent_id: str | None = None
    source: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    created_at: str | None = None

    @property
    def is_null(self) -> bool:
        return self.kind.startswith(NULL_PREFIX)


@dataclass
class Verdict:
    """A judge's decision on one episode."""

    episode_id: str
    judge: str
    passed: bool
    version: str = "1"
    score: float | None = None
    failure_type: str | None = None
    rationale: str | None = None
    cost_usd: float | None = None
    latency_s: float | None = None
    created_at: str | None = None

    @property
    def prob(self) -> float:
        """The judge's probability of success: its score if it gave one, else its verdict."""
        if self.score is not None:
            return float(self.score)
        return 1.0 if self.passed else 0.0


@dataclass
class Label:
    """A human (or constructed) ground-truth label for one episode."""

    episode_id: str
    passed: bool
    labeller: str = "human"
    failure_type: str | None = None
    failure_step: int | None = None
    notes: str | None = None
    adjudicated: bool = False
    created_at: str | None = None


@dataclass
class Estimate:
    """A success-rate estimate with its interval and how it was made."""

    value: float
    ci_low: float
    ci_high: float
    n_episodes: int
    n_labels: int
    n_eff: float
    method: str
    lam: float = 0.0
    variance: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def half_width(self) -> float:
        return (self.ci_high - self.ci_low) / 2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["half_width"] = self.half_width
        return d


@dataclass(frozen=True)
class Scope:
    """Which episodes a question is about."""

    policy: str | None = None
    task: str | None = None
    kind: str = REAL

    def contains(self, episode: Episode) -> bool:
        if self.policy is not None and episode.policy != self.policy:
            return False
        if self.task is not None and episode.task != self.task:
            return False
        if self.kind == "any":
            return True
        if self.kind == "null":
            return episode.is_null
        return episode.kind == self.kind

    def describe(self) -> str:
        parts = [f"policy={self.policy}" if self.policy else "all policies"]
        parts.append(f"task={self.task}" if self.task else "all tasks")
        if self.kind != REAL:
            parts.append(f"kind={self.kind}")
        return ", ".join(parts)
