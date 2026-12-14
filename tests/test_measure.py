from __future__ import annotations

import csv
from dataclasses import replace

import numpy as np
import pytest

from grader_engine.improve import (
    inclusion_probabilities,
    judge_values_for,
    propose_labels,
    read_sheet,
    systematic_sample,
    write_sheet,
)
from grader_engine.measure import audit, compare, estimate, judge_drift, labeller_agreement
from grader_engine.measure.data import load_scope
from grader_engine.sim import oracle_labels, simulate
from grader_engine.types import Episode, Label, Scope, Verdict

from .conftest import label_rounds


def test_inclusion_probabilities_spend_the_budget_exactly():
    u = np.array([5.0, 1, 1, 1, 0.0, 0, 0, 0, 0, 0])
    p = inclusion_probabilities(u, 4)
    assert p.sum() == pytest.approx(4)
    assert p.max() <= 1.0 and p.min() > 0
    assert p[0] == 1.0
    chosen = systematic_sample(p, np.random.default_rng(0))
    assert chosen.sum() == 4 and chosen[0]
    assert inclusion_probabilities(np.ones(3), 5).tolist() == [1.0, 1.0, 1.0]


def test_first_round_is_uniform_then_active(ws):
    truth = simulate(ws, n_per_policy=120, seed=4, trajectories=False)
    first = propose_labels(ws, Scope("ckpt-a"), 20, seed=0)
    assert first.method == "uniform" and len(first.episode_ids) == 20
    ws.add_labels(oracle_labels(truth, first.episode_ids))
    second = propose_labels(ws, Scope("ckpt-a"), 20, seed=1)
    assert second.method.startswith("active")
    assert not set(first.episode_ids) & set(second.episode_ids)


def test_second_round_narrows_interval_and_covers_truth(ws):
    truth = simulate(ws, n_per_policy=300, seed=1, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [30])
    one = estimate(ws, Scope("ckpt-a"))
    label_rounds(ws, truth, "ckpt-a", [30], seed=1)
    two = estimate(ws, Scope("ckpt-a"))
    assert two.estimate.half_width < one.estimate.half_width
    assert two.estimate.ci_low <= truth.expected["ckpt-a"] <= two.estimate.ci_high
    assert two.design == "active" and two.judge_value > 0


def test_each_round_is_a_phase_and_earlier_labels_are_known_in_later_ones(ws):
    truth = simulate(ws, n_per_policy=200, seed=2, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [30, 30])
    data = load_scope(ws, Scope("ckpt-a"), require_all_judges=True)
    first, second = data.sampling.phases
    assert first.sel.sum() == 30 and np.all(first.pi[first.sel] < 1)
    assert (second.pi[second.sel] == 1.0).sum() == 30 and second.sel.sum() == 60
    # Combined label weights stand for the scope once, not once per round.
    assert np.nansum(1 / data.pi) == pytest.approx(200, rel=0.35)


def test_more_rounds_keep_tightening_the_interval(ws):
    truth = simulate(ws, n_per_policy=400, seed=14, trajectories=False)
    widths = []
    for r in range(4):
        label_rounds(ws, truth, "ckpt-a", [30], seed=r)
        widths.append(estimate(ws, Scope("ckpt-a")).estimate.half_width)
    assert widths == sorted(widths, reverse=True)
    assert widths[-1] < 0.8 * widths[0]


def test_unfinished_sheet_and_hand_labels_warn(ws):
    truth = simulate(ws, n_per_policy=100, seed=3, trajectories=False)
    prop = propose_labels(ws, Scope("ckpt-a"), 20, seed=0)
    ws.add_labels(oracle_labels(truth, prop.episode_ids[:15]))
    res = estimate(ws, Scope("ckpt-a"))
    assert any("not labelled yet" in w for w in res.warnings)
    ws.add_labels(oracle_labels(truth, ["sim/ckpt-b/ep0001", "sim/ckpt-b/ep0002"]))
    res_b = estimate(ws, Scope("ckpt-b"))
    assert res_b.design == "uniform"
    assert any("assumed to be a random sample" in w for w in res_b.warnings)


def test_new_episodes_after_a_round_are_flagged(ws):
    truth = simulate(ws, n_per_policy=60, seed=5, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [10])
    ws.add_episodes([Episode("late", "put the object in the bin", "ckpt-a")])
    ws.add_verdicts([Verdict("late", j, True, "1", 0.9) for j in ("vlm-a", "vlm-b")])
    assert any("outside every labelling round" in w for w in estimate(ws, Scope("ckpt-a")).warnings)


def test_no_labels_gives_judge_rate_with_warning(ws):
    simulate(ws, n_per_policy=50, seed=6, trajectories=False)
    res = estimate(ws, Scope("ckpt-a"))
    assert res.estimate.n_labels == 0 and res.labels_only is None
    assert res.warnings


def test_sheet_roundtrip_and_validation(ws, tmp_path):
    simulate(ws, n_per_policy=30, seed=7, trajectories=False)
    prop = propose_labels(ws, Scope("ckpt-a"), 5, seed=0)
    first = ws.episode(prop.episode_ids[0])
    ws.add_episodes([replace(first, attributes={**first.attributes, "dataset_outcome": "success"})])
    sheet = write_sheet(ws, prop, tmp_path / "s.csv")
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    assert [r["episode_id"] for r in rows] == prop.episode_ids
    assert "vlm" not in sheet.read_text() and "dataset_outcome" not in sheet.read_text()
    rows[0]["outcome"], rows[1]["outcome"], rows[1]["failure_type"] = "yes", "fail", "grasp_slip"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    labels = read_sheet(sheet, "kevin", ws.taxonomy)
    assert [(lb.passed, lb.failure_type) for lb in labels] == [(True, None), (False, "grasp_slip")]
    rows[2]["outcome"] = "maybe"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="row 4"):
        read_sheet(sheet, "kevin")


def _population_miss_rate(ws, truth, judge: str, failure_type: str) -> float:
    eps = [e for e in ws.episodes(Scope("ckpt-a")) if truth.outcomes[e.id]["failure_type"] == failure_type]
    verdicts = {v.episode_id: v.passed for v in ws.verdicts(judge, "1")}
    return float(np.mean([verdicts[e.id] for e in eps]))


def test_audit_intervals_cover_each_judges_true_blind_spot(labelled_ws):
    ws, truth = labelled_ws
    audits = {a.judge: a for a in audit(ws, Scope("ckpt-a"))}
    for judge in ("vlm-a", "vlm-b"):
        slip = next(r for r in audits[f"{judge}@1"].by_failure_type if r["failure_type"] == "grasp_slip")
        true_rate = _population_miss_rate(ws, truth, judge, "grasp_slip")
        assert slip["missed"]["ci_low"] <= true_rate <= slip["missed"]["ci_high"]
    dark = {d["transform"]: d["passed"]["value"] for d in audits["vlm-a@1"].dark_current}
    assert dark["static"] > 0.05
    assert all(a.trust in ("use-alone", "use-with-correction", "do-not-use", "unknown") for a in audits.values())


def test_audit_separates_blind_spots_with_enough_labels(ws):
    truth = simulate(ws, n_per_policy=400, seed=8, trajectories=False)
    ids = [e.id for e in ws.episodes(Scope("ckpt-a"))]
    ws.add_labels(oracle_labels(truth, ids[::2]))
    audits = {a.judge: a for a in audit(ws, Scope("ckpt-a"))}
    miss = {
        j: next(r for r in audits[f"{j}@1"].by_failure_type if r["failure_type"] == "grasp_slip")["missed"]
        for j in ("vlm-a", "vlm-b")
    }
    assert miss["vlm-a"]["ci_low"] > miss["vlm-b"]["ci_high"]


def test_estimate_uses_the_full_calibrated_model(labelled_ws):
    ws, _ = labelled_ws
    values = judge_values_for(ws, Scope("ckpt-b"))
    assert {v["judge"] for v in values} >= {"vlm-a@1", "vlm-b@1"}
    used = [v for v in values if v["used"]]
    assert len(used) == 1 and "episode conditions" in used[0]["judge"]
    assert estimate(ws, Scope("ckpt-b")).predictor == used[0]["judge"]


def test_too_few_labels_falls_back_to_the_best_raw_judge(ws):
    truth = simulate(ws, n_per_policy=80, seed=15, trajectories=False)
    label_rounds(ws, truth, "ckpt-a", [6])
    res = estimate(ws, Scope("ckpt-a"))
    assert res.predictor in ("vlm-a@1", "vlm-b@1")


def test_condition_aware_calibration_corrects_a_shared_blind_spot(ws):
    # Both simulated judges over-pass failures in dim light; only a model that sees the condition can learn it.
    truth = simulate(ws, n_per_policy=400, seed=10, trajectories=False)
    ids = [e.id for e in ws.episodes(Scope("ckpt-a"))]
    ws.add_labels(oracle_labels(truth, ids[::3]))
    values = {v["judge"]: v["n_eff"] for v in judge_values_for(ws, Scope("ckpt-a"))}
    with_conditions = next(k for k in values if "episode conditions" in k)
    assert values[with_conditions] == max(values.values())
    assert values[with_conditions] > max(values["vlm-a@1"], values["vlm-b@1"])


def test_compare_interval_covers_the_true_gap(labelled_ws):
    ws, truth = labelled_ws
    res = compare(ws, Scope("ckpt-a"), Scope("ckpt-b"))
    gap = truth.expected["ckpt-b"] - truth.expected["ckpt-a"]
    assert res.diff.ci_low <= gap <= res.diff.ci_high
    assert res.decision in ("improved", "inconclusive")


def test_compare_decides_improved_with_more_labels(ws):
    truth = simulate(ws, n_per_policy=400, seed=9, trajectories=False)
    for policy in ("ckpt-a", "ckpt-b"):
        label_rounds(ws, truth, policy, [40, 40, 40])
    res = compare(ws, Scope("ckpt-a"), Scope("ckpt-b"))
    assert res.decision == "improved" and res.diff.ci_low > 0
    same = compare(ws, Scope("ckpt-a"), Scope("ckpt-a"))
    assert same.decision in ("equivalent", "inconclusive") and same.diff.diff == pytest.approx(0)


def test_judge_drift_and_labeller_agreement(ws):
    eps = [Episode(f"e{i}", "t", "p") for i in range(40)]
    ws.add_episodes(eps)
    rng = np.random.default_rng(0)
    truth = rng.random(40) < 0.5
    ws.add_verdicts([Verdict(e.id, "j", bool(t), "1") for e, t in zip(eps, truth)])
    flipped = truth.copy()
    flipped[:12] = True
    ws.add_verdicts([Verdict(e.id, "j", bool(t), "2") for e, t in zip(eps, flipped)])
    ws.add_labels([Label(e.id, bool(t), "ann") for e, t in zip(eps, truth)])
    ws.add_labels([Label(e.id, bool(t) if i % 10 else not t, "bob") for i, (e, t) in enumerate(zip(eps, truth))])
    d = judge_drift(ws, "j", "1", "2", Scope("p"))
    assert d.newly_passed > 0 and d.pass_rate_change > 0
    assert d.accuracy_new < d.accuracy_old
    pair = labeller_agreement(ws)[0]
    assert pair["n_shared"] == 40 and 0.85 <= pair["outcome_agreement"] < 1
