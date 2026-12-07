from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stats import Logistic
from ..types import Episode
from .data import ScopeData

MIN_LABELS_TO_CALIBRATE = 12
MAX_CATEGORIES = 6


@dataclass
class Predictor:
    """The judge signal the estimator uses: one judge's raw scores, or a cross-fitted calibrated model."""

    h: np.ndarray
    name: str
    judges: list[str]
    calibrated: bool


def condition_features(episodes: list[Episode]) -> np.ndarray:
    """Episode conditions as model inputs: one column per category, numeric attributes standardised.

    These let calibration learn where a judge is biased (for example, that it over-passes cylinders).
    """
    n = len(episodes)
    keys = sorted({k for e in episodes for k in e.attributes})
    cols: list[np.ndarray] = []
    for key in keys:
        values = [e.attributes.get(key) for e in episodes]
        present = [v for v in values if v is not None]
        if len(present) < 0.8 * n:
            continue
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present)
        distinct = sorted(set(map(str, present)))
        if numeric and len(distinct) > MAX_CATEGORIES:
            col = np.array([float(v) if v is not None else np.nan for v in values])
            col = np.where(np.isnan(col), np.nanmean(col), col)
            sd = col.std()
            cols.append((col - col.mean()) / sd if sd > 0 else np.zeros(n))
        elif 2 <= len(distinct) <= MAX_CATEGORIES:
            cols.extend(np.array([float(str(v) == d) for v in values]) for d in distinct)
    return np.column_stack(cols) if cols else np.zeros((n, 0))


def cross_fit(
    probs: np.ndarray,
    y: np.ndarray,
    pi: np.ndarray,
    conditions: np.ndarray | None = None,
    folds: int = 5,
    seed: int = 0,
) -> np.ndarray | None:
    """Out-of-fold calibrated success probabilities from judges' scores and, optionally, episode conditions.

    Each labelled episode is predicted by a model that never saw its label, so the estimator stays
    unbiased whatever the model learns; unlabelled episodes get the average of the fold models.
    Returns None when there are too few labels of each outcome.
    """
    labelled = ~np.isnan(y)
    n = int(labelled.sum())
    if n < MIN_LABELS_TO_CALIBRATE:
        return None
    yl = y[labelled]
    if yl.min() == yl.max() or min(yl.sum(), n - yl.sum()) < 3:
        return None
    z = conditions if conditions is not None else np.zeros((len(y), 0))
    k = max(2, min(folds, n // 4))
    rng = np.random.default_rng(seed)
    idx = np.nonzero(labelled)[0]
    fold = np.empty(n, dtype=int)
    fold[rng.permutation(n)] = np.arange(n) % k
    weights = 1.0 / pi
    h = np.zeros(len(y))
    unlabelled = ~labelled
    unl_preds = []
    for f in range(k):
        train, test = idx[fold != f], idx[fold == f]
        ytrain = y[train]
        if ytrain.min() == ytrain.max():
            model_pred = np.full(len(y), float(np.average(ytrain, weights=weights[train])))
            h[test] = model_pred[test]
            unl_preds.append(model_pred[unlabelled])
            continue
        model = Logistic().fit(probs[train], ytrain, weights[train], z[train])
        h[test] = model.predict(probs[test], z[test])
        if unlabelled.any():
            unl_preds.append(model.predict(probs[unlabelled], z[unlabelled]))
    if unlabelled.any():
        h[unlabelled] = np.mean(unl_preds, axis=0)
    return h


def candidate_predictors(data: ScopeData, judge: str | None = None, calibrate: str = "auto") -> list[Predictor]:
    """Every judge signal worth trying: raw scores, a calibrated model of the judges, and one that also
    sees episode conditions. calibrate: "never" keeps raw scores only; "always" keeps calibrated ones only."""
    pi = np.where(np.isnan(data.pi), 1.0, data.pi)
    keys = [judge] if judge is not None else list(data.judges)
    out: list[Predictor] = []
    if calibrate != "always":
        out += [Predictor(data.probs[:, data.column(k)], k, [k], False) for k in keys]
    if calibrate == "never":
        return out
    probs = data.probs[:, [data.column(k) for k in keys]]
    what = f"{len(keys)} judges" if len(keys) > 1 else keys[0]
    z = condition_features(data.episodes)
    for cond in ([np.zeros((len(data.episodes), 0)), z] if z.shape[1] else [z]):
        if len(keys) == 1 and not cond.shape[1] and calibrate == "auto":
            continue
        h = cross_fit(probs, data.y, pi, cond)
        if h is not None:
            name = f"calibrated model of {what}" + (" and episode conditions" if cond.shape[1] else "")
            out.append(Predictor(h, name, keys, True))
    if not out:
        out = [Predictor(data.probs[:, data.column(k)], k, [k], False) for k in keys]
    return out


def build_predictor(data: ScopeData, judge: str | None = None, calibrate: str = "auto") -> Predictor:
    """The judge signal for a scope: the most complete calibrated model that can be fitted (every judge plus
    episode conditions), else the raw judge that agrees most with the labels.

    The choice is fixed in advance rather than made by comparing estimated variances: picking the
    tightest-looking signal on the same labels made intervals cover the truth 93% of the time instead
    of 95% in simulation, for no gain in width.
    """
    if not data.judges:
        return Predictor(h=np.zeros(len(data.episodes)), name="no judge", judges=[], calibrated=False)
    candidates = candidate_predictors(data, judge, calibrate)
    calibrated = [c for c in candidates if c.calibrated]
    if calibrated:
        return calibrated[-1]
    single = judge if judge is not None else best_single_judge(data)
    return next((c for c in candidates if c.name == single), candidates[0])


def best_single_judge(data: ScopeData) -> str:
    """The judge whose verdicts agree most with the labels; the first judge when there are no labels."""
    labelled = data.labelled
    if not labelled.any():
        return data.judges[0]
    w = 1.0 / data.pi[labelled]
    scores = []
    for j, key in enumerate(data.judges):
        agree = (data.passed[labelled, j] == data.y[labelled]).astype(float)
        scores.append((float(np.average(agree, weights=w)), -j, key))
    return max(scores)[2]
