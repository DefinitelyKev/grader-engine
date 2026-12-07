from __future__ import annotations

import numpy as np
import pytest

from grader_engine.store import Workspace
from grader_engine.types import Episode, Label, Scope, Verdict


def test_open_missing_workspace_says_how_to_create(tmp_path):
    with pytest.raises(FileNotFoundError, match="init"):
        Workspace.open(tmp_path / "nope")


def test_episodes_upsert_and_scope_kinds(ws):
    ws.add_episodes(
        [Episode("a", "t1", "p1"), Episode("b", "t2", "p1"), Episode("a#null", "t1", "p1", kind="null:static")]
    )
    ws.add_episodes([Episode("a", "t1", "p1", attributes={"object": "cube"})])
    assert ws.episode("a").attributes == {"object": "cube"}
    assert [e.id for e in ws.episodes(Scope("p1"))] == ["a", "b"]
    assert [e.id for e in ws.episodes(Scope(task="t1"))] == ["a"]
    assert [e.id for e in ws.episodes(Scope(kind="null"))] == ["a#null"]
    assert len(ws.episodes(Scope(kind="any"))) == 3
    with pytest.raises(KeyError):
        ws.episode("missing")


def test_scope_contains_matches_sql_filter(ws):
    eps = [Episode("a", "t1", "p1"), Episode("b", "t1", "p2"), Episode("c", "t1", "p1", kind="null:static")]
    ws.add_episodes(eps)
    for scope in (Scope("p1"), Scope(kind="null"), Scope(kind="any"), Scope(task="t1")):
        assert [e.id for e in eps if scope.contains(e)] == [e.id for e in ws.episodes(scope)]


def test_verdict_versions_and_latest(ws):
    ws.add_episodes([Episode("a", "t", "p")])
    ws.add_verdicts([Verdict("a", "j", True, "1", 0.9), Verdict("a", "j", False, "2", 0.2)])
    assert ws.latest_version("j") == "2"
    assert [v.passed for v in ws.verdicts("j", "1")] == [True]
    assert ws.verdicts("j", "2")[0].prob == pytest.approx(0.2)
    assert Verdict("a", "k", True).prob == 1.0


def test_gold_label_prefers_adjudicated_then_majority(ws):
    ws.add_episodes([Episode(i, "t", "p") for i in ("x", "y", "z")])
    ws.add_labels(
        [
            Label("x", True, "ann"),
            Label("x", False, "bob"),
            Label("x", False, "cat"),
            Label("y", True, "ann"),
            Label("y", False, "bob", adjudicated=True),
            Label("z", True, "ann"),
            Label("z", False, "bob"),
        ]
    )
    gold = ws.gold_labels()
    assert gold["x"].passed is False
    assert gold["y"].passed is False and gold["y"].adjudicated
    assert gold["z"].labeller == "ann"


def test_trajectory_roundtrip_honours_end_frame(ws):
    traj = np.arange(20, dtype=float).reshape(10, 2)
    ref = ws.save_trajectory("ep/1", traj, 30, ["a", "b"])
    e = Episode("ep/1", "t", "p", artifacts={"trajectory": ref})
    assert np.allclose(ws.load_trajectory(e), traj)
    e.artifacts["trajectory"] = {**ref, "end_frame": 4}
    assert ws.load_trajectory(e).shape == (4, 2)
    assert ws.load_trajectory(Episode("none", "t", "p")) is None


def test_rounds_and_inclusion_records(ws):
    ws.add_episodes([Episode("a", "t", "p"), Episode("b", "t", "p")])
    rid = ws.new_round(Scope("p"), 2, "uniform")
    ws.record_inclusion(rid, [("a", 0.5, True), ("b", 0.5, False)])
    assert ws.rounds() == [(rid, Scope("p"))]
    assert ws.inclusion()["a"] == [(rid, 0.5, True)]


def test_meta_and_taxonomy(ws):
    assert "grasp_slip" in ws.taxonomy
    ws.set_taxonomy({"spill": {"stage": "late", "description": "liquid spilled"}})
    assert list(ws.taxonomy) == ["spill"]
    ws.set_meta("k", "v")
    assert ws.get_meta("k") == "v" and ws.get_meta("missing") is None


def test_a_hand_label_outranks_the_dataset_label(ws):
    ws.add_episodes([Episode(i, "t", "p") for i in ("kept", "overruled")])
    ws.add_labels(
        [
            Label("kept", False, "dataset"),
            Label("overruled", False, "dataset"),
            Label("overruled", True, "kevin"),
        ]
    )
    gold = ws.gold_labels()
    assert gold["kept"].passed is False and gold["kept"].labeller == "dataset"
    assert gold["overruled"].passed is True and gold["overruled"].labeller == "kevin"
