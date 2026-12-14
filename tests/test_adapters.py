from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from grader_engine.adapters import export_jsonl, import_jsonl, import_lerobot, trajectory_features
from grader_engine.store import Workspace
from grader_engine.types import Scope

from .conftest import SO101

NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


def _frames(ep: int, length: int, success: bool | None) -> dict[str, list]:
    t = np.linspace(0, 1, length)
    states = np.column_stack([np.sin(np.pi * t) * (10 + ep)] * 5 + [np.where((t > 0.3) & (t < 0.7), 2.0, 20.0)])
    cols: dict[str, list] = {
        "episode_index": [ep] * length,
        "frame_index": list(range(length)),
        "task_index": [ep % 2] * length,
        "timestamp": list(t * length / 30),
        "observation.state": states.tolist(),
        "action": (states + 0.5).tolist(),
    }
    if success is not None:
        cols["next.success"] = [False] * (length - 1) + [success]
    return cols


def _info(version: str, with_success: bool) -> dict:
    info = {
        "codebase_version": version,
        "fps": 30,
        "chunks_size": 1000,
        "features": {"observation.state": {"dtype": "float32", "shape": [6], "names": NAMES}},
    }
    if version.startswith("v3"):
        info["data_path"] = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    return info


def make_v3(root: Path, lengths: list[int], success: list[bool | None]) -> Path:
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(_info("v3.0", success[0] is not None)))
    pq.write_table(
        pa.table({"task_index": [0, 1], "task": ["pick the cube", "pick the brick"]}), root / "meta" / "tasks.parquet"
    )
    rows = {"episode_index": [], "tasks": [], "length": []}
    data: dict[str, list] = {}
    for ep, (n, s) in enumerate(zip(lengths, success)):
        rows["episode_index"].append(ep)
        rows["tasks"].append(["pick the cube" if ep % 2 == 0 else "pick the brick"])
        rows["length"].append(n)
        for k, v in _frames(ep, n, s).items():
            data.setdefault(k, []).extend(v)
    pq.write_table(pa.table(rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table(data), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def make_v21(root: Path, lengths: list[int]) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(_info("v2.1", False)))
    (root / "meta" / "tasks.jsonl").write_text(
        '{"task_index": 0, "task": "stack"}\n{"task_index": 1, "task": "unstack"}\n'
    )
    (root / "meta" / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": ep, "tasks": ["stack"], "length": n}) + "\n" for ep, n in enumerate(lengths)
        )
    )
    for ep, n in enumerate(lengths):
        pq.write_table(pa.table(_frames(ep, n, None)), root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
    return root


def test_import_lerobot_v3_with_success_flags(ws, tmp_path):
    root = make_v3(tmp_path / "ds3", [40, 55, 30], [True, False, True])
    attrs = {"0": {"object": "cube"}, "1": {"object": "brick"}}
    res = import_lerobot(ws, str(root), "ckpt-1", name="toy", attributes=attrs, download=False)
    assert (res.version, res.n_episodes, res.n_labels) == ("v3.0", 3, 3)
    eps = {e.id: e for e in ws.episodes(Scope("ckpt-1"))}
    assert set(eps) == {"toy/ep0000", "toy/ep0001", "toy/ep0002"}
    assert eps["toy/ep0001"].task == "pick the brick"
    assert eps["toy/ep0000"].attributes == {"object": "cube"} and eps["toy/ep0002"].attributes == {}
    assert eps["toy/ep0001"].features["n_frames"] == 55
    assert eps["toy/ep0001"].features["tracking_error"] == pytest.approx(0.5)
    assert ws.load_trajectory(eps["toy/ep0001"]).shape == (55, 6)
    gold = ws.gold_labels()
    assert [gold[i].passed for i in sorted(gold)] == [True, False, True]


def test_import_lerobot_reads_droid_style_one_element_success_flags(ws, tmp_path):
    root = make_v3(tmp_path / "droid", [20, 25], [None, None])
    data = root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(data)
    flags = [[True]] * 20 + [[False]] * 25
    pq.write_table(table.append_column("is_episode_successful", pa.array(flags, pa.list_(pa.bool_()))), data)
    res = import_lerobot(ws, str(root), "droid", name="droid", download=False)
    assert res.n_labels == 2
    gold = ws.gold_labels()
    assert [gold[i].passed for i in sorted(gold)] == [True, False]


def test_import_lerobot_audit_labels_keeps_the_claimed_outcome_as_an_attribute(ws, tmp_path):
    root = make_v3(tmp_path / "audit", [20, 25, 30], [True, False, True])
    res = import_lerobot(ws, str(root), "droid", name="aud", download=False, audit_labels=True)
    assert res.n_episodes == 3 and res.n_labels == 0 and ws.labels() == []
    outcomes = [e.attributes["dataset_outcome"] for e in ws.episodes(Scope("droid"))]
    assert outcomes == ["success", "failure", "success"]


def test_import_lerobot_audit_labels_with_provenance_outcome(ws, tmp_path):
    root = make_v21(tmp_path / "prov", [20, 25])
    import_lerobot(ws, str(root), "demos", outcome="success", download=False, audit_labels=True)
    assert ws.labels() == []
    assert {e.attributes["dataset_outcome"] for e in ws.episodes(Scope("demos"))} == {"success"}


def test_import_lerobot_without_success_flags_adds_no_labels(ws, tmp_path):
    root = make_v3(tmp_path / "plain", [20, 25], [None, None])
    res = import_lerobot(ws, str(root), "demos", download=False)
    assert res.n_episodes == 2 and res.n_labels == 0


def test_import_lerobot_v21_subset_labelled_success_by_outcome(ws, tmp_path):
    root = make_v21(tmp_path / "ds21", [20, 25, 30, 35])
    res = import_lerobot(ws, str(root), "demos", episodes=[1, 3], outcome="success", download=False)
    assert res.version == "v2.1" and res.n_episodes == 2 and res.n_labels == 2
    assert [e.task for e in ws.episodes(Scope("demos"))] == ["stack", "stack"]
    assert all(lb.labeller == "dataset" and lb.passed for lb in ws.labels())


def test_import_a_failure_set_with_a_neutral_task_and_shared_conditions(ws, tmp_path):
    root = make_v21(tmp_path / "fails", [20, 25])
    attrs = {"1": {"object": "cube"}}
    res = import_lerobot(
        ws,
        str(root),
        "teleop",
        outcome="failure",
        task="stack the blocks",
        common={"setup": "lab-a", "object": "any"},
        attributes=attrs,
        download=False,
    )
    assert res.n_labels == 2 and not any(lb.passed for lb in ws.labels())
    eps = ws.episodes(Scope("teleop"))
    assert {e.task for e in eps} == {"stack the blocks"}
    assert eps[0].attributes == {"setup": "lab-a", "object": "any"}
    assert eps[1].attributes == {"setup": "lab-a", "object": "cube"}
    with pytest.raises(ValueError):
        import_lerobot(ws, str(root), "x", outcome="maybe", download=False)


def test_import_lerobot_rejects_a_folder_without_metadata(ws, tmp_path):
    with pytest.raises(FileNotFoundError):
        import_lerobot(ws, str(tmp_path), "x", download=False)


def test_trajectory_features_count_gripper_closures():
    t = np.linspace(0, 1, 90)
    grip = np.where((t > 0.2) & (t < 0.4), 0.0, 30.0) + np.where((t > 0.6) & (t < 0.8), -30.0, 0.0)
    states = np.column_stack([np.sin(t)] * 5 + [grip])
    f = trajectory_features(states, None, NAMES, 30)
    assert f["gripper_closures"] == 2 and f["duration_s"] == pytest.approx(3.0)
    assert trajectory_features(states[:1], None, NAMES, 30)["n_frames"] == 1


@pytest.mark.real_data
@pytest.mark.skipif(not (SO101 / "meta" / "info.json").exists(), reason="SO-101 dataset not downloaded")
def test_import_real_so101_dataset(ws):
    res = import_lerobot(ws, str(SO101), "teleop", name="so101", outcome="success", download=False)
    assert res.version.startswith("v3") and res.n_episodes == 50
    e = ws.episodes(Scope("teleop"))[3]
    assert e.task == "pink lego brick into the transparent box"
    videos = e.artifacts["videos"]
    assert set(videos) == {"observation.images.side", "observation.images.up"}
    assert 0 < videos["observation.images.up"]["from_s"] < videos["observation.images.up"]["to_s"]
    assert ws.load_trajectory(e).shape[1] == 6


def test_jsonl_roundtrip_with_inline_and_separate_verdicts(ws, tmp_path):
    lines = [
        {
            "id": "a1",
            "task": "refund",
            "policy": "agent-v1",
            "attributes": {"tier": "gold"},
            "artifacts": {"transcript": "hi"},
            "verdicts": [{"judge": "llm", "passed": True, "score": 0.8}],
            "labels": [{"passed": False, "labeller": "kim"}],
        },
        {"id": "a2", "task": "refund", "policy": "agent-v1", "trajectory": [[0, 1], [1, 2], [2, 3]], "fps": 10},
        {"episode_id": "a2", "judge": "llm", "passed": False, "score": 0.1, "failure_type": "other"},
        {"episode_id": "a2", "labeller": "kim", "passed": False},
    ]
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert import_jsonl(ws, src) == {"episodes": 2, "verdicts": 2, "labels": 2}
    assert ws.episode("a1").system == "agent"
    assert ws.load_trajectory(ws.episode("a2")).shape == (3, 2)
    out = tmp_path / "out.jsonl"
    assert export_jsonl(ws, out) == 2
    other = Workspace.create(tmp_path / "ws2")
    assert import_jsonl(other, out) == {"episodes": 2, "verdicts": 2, "labels": 2}
    assert other.gold_labels()["a1"].passed is False
    other.close()


@pytest.mark.parametrize(
    "line, message",
    [
        ({"id": "x", "task": "t"}, "missing"),
        ({"id": "x", "task": "t", "policy": "p", "verdicts": [{"judge": "j", "passed": True, "score": 2}]}, "outside"),
        ({"episode_id": "x", "judge": "j"}, "needs"),
    ],
)
def test_jsonl_errors_name_the_line(ws, tmp_path, line, message):
    src = tmp_path / "bad.jsonl"
    src.write_text('{"id": "ok", "task": "t", "policy": "p"}\n' + json.dumps(line) + "\n")
    with pytest.raises(ValueError, match=f"line 2.*{message}"):
        import_jsonl(ws, src)
