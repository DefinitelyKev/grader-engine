from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..stats import Design, Phase
from ..store import Workspace
from ..types import Episode, Label, Scope, Verdict


@dataclass
class ScopeData:
    """Everything the measurement layer needs about one scope, as aligned arrays.

    Row i of every array is `episodes[i]`. Column j of `probs` and `passed` is `judges[j]`.
    `sampling` is how the labels were chosen, for estimation; `pi` is 1 over the number of episodes
    each label stands for, for weighting descriptive rates such as a judge's error rates.
    """

    scope: Scope
    episodes: list[Episode]
    judges: list[str]
    probs: np.ndarray
    passed: np.ndarray
    y: np.ndarray
    pi: np.ndarray
    labels: dict[str, Label]
    verdicts: dict[str, dict[str, Verdict]]
    design: str
    sampling: Design
    warnings: list[str] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [e.id for e in self.episodes]

    @property
    def labelled(self) -> np.ndarray:
        return ~np.isnan(self.y)

    @property
    def n_labels(self) -> int:
        return int(self.labelled.sum())

    def column(self, judge: str) -> int:
        return self.judges.index(judge)

    def subset(self, mask: np.ndarray) -> ScopeData:
        mask = np.asarray(mask, dtype=bool)
        keep = [e for e, m in zip(self.episodes, mask) if m]
        ids = {e.id for e in keep}
        return ScopeData(
            scope=self.scope,
            episodes=keep,
            judges=list(self.judges),
            probs=self.probs[mask],
            passed=self.passed[mask],
            y=self.y[mask],
            pi=self.pi[mask],
            labels={k: v for k, v in self.labels.items() if k in ids},
            verdicts={k: v for k, v in self.verdicts.items() if k in ids},
            design=self.design,
            sampling=self.sampling.subset(mask),
            warnings=list(self.warnings),
        )


def judge_key(judge: str, version: str) -> str:
    return f"{judge}@{version}"


def resolve_judges(ws: Workspace, judges: list[str] | None) -> list[str]:
    """Turn names like `claude` or `claude@2` into `name@version` keys; default every judge's latest version."""
    if not judges:
        names = sorted({j["judge"] for j in ws.judges()})
        return [judge_key(n, ws.latest_version(n)) for n in names]
    out = []
    for spec in judges:
        if "@" in spec:
            out.append(spec)
        else:
            out.append(judge_key(spec, ws.latest_version(spec)))
    return out


def load_scope(
    ws: Workspace,
    scope: Scope,
    judges: list[str] | None = None,
    require_all_judges: bool = False,
) -> ScopeData:
    """Assemble a scope's episodes, judge columns, gold labels and inclusion probabilities."""
    episodes = ws.episodes(scope)
    keys = resolve_judges(ws, judges) if (judges or ws.judges()) else []
    verdict_map: dict[str, dict[str, Verdict]] = {}
    for key in keys:
        name, version = key.split("@", 1)
        for v in ws.verdicts(judge=name, version=version):
            verdict_map.setdefault(v.episode_id, {})[key] = v
    warnings: list[str] = []
    if require_all_judges and keys:
        before = len(episodes)
        episodes = [e for e in episodes if all(k in verdict_map.get(e.id, {}) for k in keys)]
        dropped = before - len(episodes)
        if dropped:
            warnings.append(f"{dropped} episodes in scope lack a verdict from every judge and were left out.")

    n = len(episodes)
    probs = np.full((n, len(keys)), np.nan)
    passed = np.full((n, len(keys)), np.nan)
    for i, e in enumerate(episodes):
        for j, key in enumerate(keys):
            found = verdict_map.get(e.id, {}).get(key)
            if found is not None:
                probs[i, j] = found.prob
                passed[i, j] = float(found.passed)

    gold = ws.gold_labels()
    labels = {e.id: gold[e.id] for e in episodes if e.id in gold}
    y = np.array([float(labels[e.id].passed) if e.id in labels else np.nan for e in episodes])
    sampling, design, design_warnings = _design(ws, episodes, labels)
    warnings.extend(design_warnings)
    weights = sampling.label_weights(len(episodes))
    pi = np.where(weights > 0, 1.0 / np.maximum(weights, 1e-12), np.nan)
    return ScopeData(
        scope=scope,
        episodes=episodes,
        judges=keys,
        probs=probs,
        passed=passed,
        y=y,
        pi=pi,
        labels=labels,
        verdicts={e.id: verdict_map.get(e.id, {}) for e in episodes},
        design=design,
        sampling=sampling,
        warnings=warnings,
    )


def _design(ws: Workspace, episodes: list[Episode], labels: dict[str, Label]) -> tuple[Design, str, list[str]]:
    """The sampling design behind the labels, as one phase per labelling round plus one for other labels.

    Round phases: a round speaks for the episodes in its scope that were candidates (unlabelled when it
    ran) or already labelled (known values, probability 1). Episodes it chose that never got a label are
    treated as missing at random, by scaling its probabilities by the share answered. Labels outside every
    round's reach are treated as a uniform random sample of the episodes no round covers.
    """
    n = len(episodes)
    index = {e.id: i for i, e in enumerate(episodes)}
    labelled = np.array([e.id in labels for e in episodes], dtype=bool)
    records = ws.inclusion()
    gold = ws.gold_labels()
    phases: list[Phase] = []
    warnings: list[str] = []
    sampled_rounds = 0
    for rid, sc in ws.rounds():
        in_scope = np.array([sc.contains(e) for e in episodes], dtype=bool)
        if not in_scope.any():
            continue
        pi = np.full(n, np.nan)
        chosen = np.zeros(n, dtype=bool)
        n_selected = n_answered = 0
        for eid, rows in records.items():
            for r, p, sel in rows:
                if r != rid:
                    continue
                n_selected += sel
                n_answered += sel and eid in gold
                if eid in index:
                    pi[index[eid]] = p
                    chosen[index[eid]] = sel
        candidate = ~np.isnan(pi)
        if n_answered < n_selected:
            warnings.append(
                f"Round {rid}: {n_selected - n_answered} of {n_selected} chosen episodes are not labelled yet; the "
                "rest are assumed missing at random. Finish the sheet to remove this assumption."
            )
        pi = pi * (n_answered / n_selected if n_selected else 1.0)
        known = in_scope & ~candidate & labelled
        pi[known] = 1.0
        sel = known | (candidate & chosen & labelled)
        if not (candidate & chosen & labelled).any():
            continue
        phases.append(Phase(domain=in_scope & (candidate | known), pi=np.clip(pi, 1e-6, 1.0), sel=sel))
        sampled_rounds += 1
    covered = np.zeros(n, dtype=bool)
    for ph in phases:
        covered |= ph.domain
    rest = ~covered
    manual = rest & labelled
    if rest.any():
        rate = manual.sum() / rest.sum()
        phases.append(Phase(domain=rest, pi=np.where(rest, max(rate, 1e-6), np.nan), sel=manual))
        if manual.any() and manual.sum() < rest.sum():
            warnings.append(
                f"{int(manual.sum())} labels were not chosen by the engine; they are assumed to be a random sample. "
                "If they were picked by hand (for example, only interesting failures), the estimate is biased."
            )
        gaps = int((rest & ~labelled).sum()) if sampled_rounds else 0
        if gaps and not manual.any():
            warnings.append(
                f"{gaps} unlabelled episodes are outside every labelling round (added after it, or chosen earlier "
                "and never labelled). Propose a new round to cover them."
            )
    if sampled_rounds:
        kind = "mixed" if manual.any() else "active"
    else:
        kind = "uniform" if manual.any() else "none"
    return Design(phases), kind, warnings
