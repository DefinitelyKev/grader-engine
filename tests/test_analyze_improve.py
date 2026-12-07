from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from grader_engine.analyze import Condition, analyze, build_envelope, find_onset
from grader_engine.improve import build_suite, gate, load_suite, recommend
from grader_engine.improve.gate import Check, Suite
from grader_engine.sim import DEFAULT_POLICIES, SimPolicy, simulate
from grader_engine.types import Episode, Scope

from .conftest import label_rounds


@pytest.fixture(scope="module")
def analysis(labelled_ws):
    ws, truth = labelled_ws
    return analyze(ws, Scope("ckpt-a")), truth


def test_condition_matching_and_roundtrip():
    e = Episode("e", "t", "p", attributes={"object": "cube", "x": 0.2, "flag": True})
    assert Condition("object", "=", "cube").matches(e)
    assert Condition("x", "<=", 0.25).matches(e) and not Condition("x", ">", 0.25).matches(e)
    assert not Condition("flag", "<=", 1).matches(e)
    assert not Condition("missing", "=", "a").matches(e)
    c = Condition("x", ">", 0.1)
    assert Condition.from_dict(c.to_dict()) == c


def test_planted_weak_slice_is_found_with_a_correct_estimate(analysis):
    a, truth = analysis
    cyl = next(s for s in a.slices if s.describe == "object = cylinder")
    assert cyl.significant and cyl.impact > 0
    policy = next(p for p in DEFAULT_POLICIES if p.name == "ckpt-a")
    true_rate = np.mean([policy.p_success({"object": "cylinder", "position": pos}) for pos in ("near", "far")])
    assert cyl.estimate.ci_low <= true_rate <= cyl.estimate.ci_high
    assert a.slices[0].significant


def test_slices_rarely_flag_an_attribute_with_no_effect(ws):
    flat = [SimPolicy("flat", 0.4, {})]
    hits = 0
    for seed in range(6):
        ws.conn.execute("DELETE FROM inclusion")
        ws.conn.execute("DELETE FROM rounds")
        ws.conn.execute("DELETE FROM labels")
        ws.conn.execute("DELETE FROM verdicts")
        ws.conn.execute("DELETE FROM episodes")
        truth = simulate(ws, n_per_policy=200, policies=flat, seed=100 + seed, trajectories=False, null_per_policy=0)
        label_rounds(ws, truth, "flat", [40], seed=seed)
        hits += sum(s.significant for s in analyze(ws, Scope("flat")).slices)
    assert hits <= 2


def test_clusters_recover_failure_modes_from_behaviour(analysis):
    a, truth = analysis
    assert a.clusters.k >= 4
    majority = 0
    total = 0
    for c in a.clusters.clusters:
        types = Counter(truth.outcomes[e]["failure_type"] or "success" for e in c.episode_ids)
        majority += types.most_common(1)[0][1]
        total += c.size
    assert majority / total >= 0.9
    assert any(name.startswith("deviation ") for name in a.clusters.features)


def test_clusters_fall_back_to_features_without_trajectories(ws):
    truth = simulate(ws, n_per_policy=150, seed=11, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [30])
    a = analyze(ws, Scope("ckpt-a"))
    assert any("No trajectories" in n for n in a.clusters.notes) or a.clusters.k == 1
    assert a.localization.notes  # no envelope without trajectories


def test_onset_localisation_matches_planted_onsets(analysis):
    a, _ = analysis
    medians = a.localization.by_failure_type
    planted = {"approach_miss": 0.15, "grasp_miss": 0.35, "grasp_slip": 0.55, "placement_miss": 0.85}
    for ftype, onset in planted.items():
        assert medians[ftype] == pytest.approx(onset, abs=0.06)


def test_find_onset_on_a_clean_deviation():
    t = np.linspace(0, 1, 120)[:, None]
    good = [np.sin(np.pi * t) + 0.01 * k for k in range(6)]
    env = build_envelope(good)
    bad = np.sin(np.pi * t) + np.where(t > 0.5, 2.0, 0.0)
    onset = find_onset(bad, env)
    assert onset.progress == pytest.approx(0.5, abs=0.03)
    assert onset.signature[0] > 3
    assert find_onset(good[0], env).progress is None


def test_recommendations_point_at_the_real_problems(labelled_ws):
    ws, _ = labelled_ws
    recs = recommend(ws, Scope("ckpt-a"))
    kinds = Counter(r.kind for r in recs)
    assert kinds["fix-judge"] >= 1 and kinds["collect"] >= 1
    assert any("cylinder" in r.title for r in recs if r.kind == "collect")
    assert [r.priority for r in recs] == sorted((r.priority for r in recs), reverse=True)


def test_first_recommendation_without_labels_is_to_label(ws):
    simulate(ws, n_per_policy=60, seed=12, trajectories=False)
    recs = recommend(ws, Scope("ckpt-a"))
    assert recs[0].kind == "label" and "first batch" in recs[0].title


def test_suite_is_saved_and_gate_decides(labelled_ws):
    ws, _ = labelled_ws
    suite = build_suite(ws, Scope("ckpt-a"))
    assert suite.checks[0].name == "overall"
    assert any(c.condition == Condition("object", "=", "cylinder") for c in suite.checks)
    loaded = load_suite(ws)
    assert loaded is not None and [c.name for c in loaded.checks] == [c.name for c in suite.checks]
    forward = gate(ws, "ckpt-a", "ckpt-b", suite=loaded)
    backward = gate(ws, "ckpt-b", "ckpt-a", suite=loaded)
    assert forward.verdict in ("pass", "inconclusive") and forward.exit_code in (0, 2)
    assert backward.verdict in ("fail", "inconclusive") and backward.exit_code in (1, 2)
    assert forward.verdict == "pass" or backward.verdict == "fail"


def test_gate_fails_on_a_slice_regression_even_when_overall_improves(ws):
    policies = [
        SimPolicy("base", 0.6, {"object=cylinder": 1.5}),
        SimPolicy("cand", 1.4, {"object=cylinder": -2.5}),
    ]
    truth = simulate(ws, n_per_policy=400, policies=policies, seed=13, null_per_policy=0)
    for p in ("base", "cand"):
        label_rounds(ws, truth, p, [50, 50])
    suite = Suite(None, "base", [Check("slice: object = cylinder", Condition("object", "=", "cylinder"), 0.85, 30)])
    result = gate(ws, "base", "cand", suite=suite)
    assert result.verdict == "fail" and result.exit_code == 1
    assert any("cylinder" in r for r in result.reasons)


def test_gate_needs_episodes_on_both_sides(labelled_ws):
    ws, _ = labelled_ws
    with pytest.raises(ValueError):
        gate(ws, "ckpt-a", "no-such-policy")


def test_gate_is_inconclusive_when_a_side_has_no_labels(ws):
    truth = simulate(ws, n_per_policy=100, seed=16, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [30])
    result = gate(ws, "ckpt-a", "ckpt-b")
    assert result.verdict == "inconclusive" and result.exit_code == 2
    assert "No human labels for ckpt-b" in result.reasons[0]


def test_label_recommendation_asks_for_rollouts_when_labels_cannot_reach_the_target(ws):
    truth = simulate(ws, n_per_policy=80, seed=17, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [20])
    rec = next(r for r in recommend(ws, Scope("ckpt-a")) if r.kind == "label")
    assert rec.title.startswith("Run more rollouts: 80 cannot give")
    assert "60 unlabelled" in rec.detail
