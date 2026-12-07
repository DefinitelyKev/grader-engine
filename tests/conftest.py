from __future__ import annotations

from pathlib import Path

import pytest

from grader_engine.improve import propose_labels
from grader_engine.sim import SimTruth, oracle_labels, simulate
from grader_engine.store import Workspace
from grader_engine.types import Scope

ROOT = Path(__file__).resolve().parents[1]
SO101 = ROOT / ".data" / "lerobot__svla_so101_pickplace"


@pytest.fixture
def ws(tmp_path: Path):
    w = Workspace.create(tmp_path / "ws")
    yield w
    w.close()


def label_rounds(ws: Workspace, truth: SimTruth, policy: str, budgets: list[int], seed: int = 0) -> None:
    for r, budget in enumerate(budgets):
        prop = propose_labels(ws, Scope(policy), budget, seed=seed * 100 + r)
        ws.add_labels(oracle_labels(truth, prop.episode_ids))


@pytest.fixture(scope="session")
def labelled_ws(tmp_path_factory: pytest.TempPathFactory):
    """Two simulated checkpoints, 300 rollouts each, with three labelling rounds of 40 per checkpoint."""
    w = Workspace.create(tmp_path_factory.mktemp("sim") / "ws")
    truth = simulate(w, n_per_policy=300, seed=0)
    for policy in ("ckpt-a", "ckpt-b"):
        label_rounds(w, truth, policy, [40, 40, 40])
    yield w, truth
    w.close()
