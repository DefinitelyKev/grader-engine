from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from ..stats import cohen_kappa
from ..store import Workspace

MACHINE_LABELLERS = {"construction", "dataset"}


def labeller_agreement(ws: Workspace) -> list[dict[str, Any]]:
    """Agreement between every pair of human labellers on the episodes both labelled.

    This is the ceiling a judge can be held to: no judge can agree with one human more than
    two humans agree with each other.
    """
    by: dict[str, dict[str, Any]] = {}
    for lb in ws.labels():
        if lb.labeller in MACHINE_LABELLERS:
            continue
        by.setdefault(lb.labeller, {})[lb.episode_id] = lb
    out = []
    for a, b in itertools.combinations(sorted(by), 2):
        shared = sorted(set(by[a]) & set(by[b]))
        if not shared:
            continue
        pa = np.array([by[a][e].passed for e in shared])
        pb = np.array([by[b][e].passed for e in shared])
        both_fail = [e for e in shared if not by[a][e].passed and not by[b][e].passed]
        ta = [by[a][e].failure_type or "unspecified" for e in both_fail]
        tb = [by[b][e].failure_type or "unspecified" for e in both_fail]
        out.append(
            {
                "labellers": [a, b],
                "n_shared": len(shared),
                "outcome_agreement": float(np.mean(pa == pb)),
                "outcome_kappa": cohen_kappa(pa, pb),
                "n_both_failed": len(both_fail),
                "failure_type_agreement": float(np.mean(np.array(ta) == np.array(tb))) if both_fail else math.nan,
            }
        )
    return out
