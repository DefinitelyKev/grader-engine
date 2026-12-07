from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


class Logistic:
    """L2-regularised logistic regression fitted by iteratively reweighted least squares.

    Inputs are judge probabilities; they are mapped to log-odds so a single calibrated judge
    is a straight line in the feature space.
    """

    def __init__(self, l2: float = 1.0, max_iter: int = 50):
        self.l2 = l2
        self.max_iter = max_iter
        self.coef: np.ndarray | None = None

    @staticmethod
    def design(x: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        """Intercept, judge log-odds, then any extra columns (episode conditions) as they are."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        cols = [np.ones(len(x)), _logit(x)]
        if extra is not None and extra.shape[1]:
            cols.append(extra)
        return np.column_stack(cols)

    def fit(
        self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, extra: np.ndarray | None = None
    ) -> Logistic:
        X = self.design(x, extra)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w * len(w) / w.sum()
        beta = np.zeros(X.shape[1])
        penalty = np.full(X.shape[1], self.l2)
        penalty[0] = 1e-6
        for _ in range(self.max_iter):
            p = _sigmoid(X @ beta)
            grad = X.T @ (w * (y - p)) - penalty * beta
            hess = (X * (w * p * (1 - p))[:, None]).T @ X + np.diag(penalty)
            step = np.linalg.solve(hess, grad)
            beta = beta + step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.coef = beta
        return self

    def predict(self, x: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("Model is not fitted")
        return _sigmoid(self.design(x, extra) @ self.coef)


def kmeans(
    x: np.ndarray, k: int, seed: int = 0, n_init: int = 8, max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray, float]:
    """k-means with k-means++ seeding; returns (assignments, centres, inertia) of the best restart."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    best: tuple[np.ndarray, np.ndarray, float] | None = None
    for _ in range(n_init):
        centres = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d2 = np.min(((x[:, None, :] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(len(x), 1 / len(x))
            centres.append(x[rng.choice(len(x), p=probs)])
        c = np.array(centres)
        assign = np.zeros(len(x), dtype=int)
        for it in range(max_iter):
            d = ((x[:, None, :] - c[None]) ** 2).sum(-1)
            new = d.argmin(axis=1)
            if it > 0 and np.array_equal(new, assign):
                break
            assign = new
            for j in range(k):
                members = x[assign == j]
                if len(members):
                    c[j] = members.mean(axis=0)
        inertia = float(((x - c[assign]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (assign.copy(), c.copy(), inertia)
    assert best is not None
    return best


def silhouette(x: np.ndarray, assign: np.ndarray) -> float:
    """Mean silhouette width; 0 when there is only one cluster."""
    x = np.asarray(x, dtype=float)
    labels = np.unique(assign)
    if len(labels) < 2:
        return 0.0
    d = np.sqrt(((x[:, None, :] - x[None]) ** 2).sum(-1))
    scores = []
    for i in range(len(x)):
        own = assign == assign[i]
        if own.sum() <= 1:
            scores.append(0.0)
            continue
        a = d[i, own].sum() / (own.sum() - 1)
        b = min(d[i, assign == other].mean() for other in labels if other != assign[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd
