from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from grader_engine.improve import propose_labels
from grader_engine.labelling import LabelServer, round_queue, scope_queue, serve
from grader_engine.types import Episode, Label, Scope, Verdict

from .test_judges import _two_episode_video


@pytest.fixture
def server(ws, tmp_path) -> Iterator[tuple[str, LabelServer]]:
    video = _two_episode_video(tmp_path / "v.mp4")
    eps = [
        Episode(
            f"e{i}",
            "put the cube in the bowl",
            "ckpt",
            attributes={"object": "cube", "dataset_outcome": "success"},
            artifacts={
                "fps": 30,
                "videos": {"observation.images.top": {"path": str(video), "from_s": i, "to_s": i + 1.0}},
            },
        )
        for i in range(2)
    ] + [Episode("other", "stack", "ckpt-2")]
    ws.add_episodes(eps)
    ws.add_verdicts([Verdict("e0", "vlm", passed=True, score=0.9)])
    ws.add_labels([Label("e1", True, "someone-else")])
    app = LabelServer(ws.root, scope_queue(ws, Scope("ckpt")), "kevin")
    httpd = serve(app, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", app
    httpd.shutdown()
    httpd.server_close()


def get(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def post(url: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_queue_hide_verdicts_and_other_labellers(server):
    base, _ = server
    status, headers, page = get(base + "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html") and b"Label episodes" in page
    _, _, raw = get(base + "/api/state")
    state = json.loads(raw)
    assert [i["id"] for i in state["items"]] == ["e0", "e1"]
    assert all(i["label"] is None for i in state["items"])
    assert "vlm" not in raw.decode() and "someone-else" not in raw.decode()
    assert {t["name"] for t in state["taxonomy"]} >= {"grasp_miss", "placement_miss"}
    assert all(i["attributes"] == {"object": "cube"} for i in state["items"])
    _, _, one = get(base + "/api/episode?ep=e0")
    assert json.loads(one)["attributes"] == {"object": "cube"}


def test_episode_frames_and_video_ranges(server):
    base, _ = server
    _, _, raw = get(base + "/api/episode?ep=e1")
    ep = json.loads(raw)
    cam = ep["cameras"][0]
    assert cam["name"] == "top" and (cam["from_s"], cam["to_s"]) == (1, 2.0) and len(cam["frames"]) == 12
    assert all(1.0 <= f["t"] < 2.0 for f in cam["frames"])
    status, headers, jpeg = get(base + cam["frames"][0]["url"])
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and jpeg[:2] == b"\xff\xd8"
    status, headers, part = get(base + cam["video"], {"Range": "bytes=0-99"})
    total = int(headers["Content-Range"].split("/")[1])
    assert status == 206 and len(part) == 100 and headers["Content-Range"] == f"bytes 0-99/{total}"
    status, headers, whole = get(base + cam["video"])
    assert status == 200 and len(whole) == total == int(headers["Content-Length"]) and whole[:100] == part
    status, _, tail = get(base + cam["video"], {"Range": "bytes=-10"})
    assert status == 206 and len(tail) == 10
    status, headers, _ = get(base + cam["video"], {"Range": f"bytes={total}-"})
    assert status == 416 and headers["Content-Range"] == f"bytes */{total}"


def test_only_queued_episodes_are_served(server):
    base, _ = server
    for path in ("/api/episode?ep=other", "/video?ep=other&cam=0", "/frame?ep=..%2F..%2Fengine.db&cam=0&i=0"):
        assert get(base + path)[0] == 404
    assert get(base + "/video?ep=e0&cam=5")[0] == 400


def test_saving_labels(server, ws):
    base, _ = server
    status, res = post(
        base + "/api/label",
        {
            "episode_id": "e0",
            "outcome": "failure",
            "failure_type": "grasp_slip",
            "failure_step": 14,
            "notes": " slipped ",
        },
    )
    assert status == 200 and res["label"]["failure_type"] == "grasp_slip"
    status, _ = post(base + "/api/label", {"episode_id": "e1", "outcome": "success", "failure_type": "grasp_slip"})
    assert status == 200
    mine = {lb.episode_id: lb for lb in ws.labels() if lb.labeller == "kevin"}
    assert not mine["e0"].passed and mine["e0"].failure_step == 14 and mine["e0"].notes == "slipped"
    assert mine["e1"].passed and mine["e1"].failure_type is None
    state = json.loads(get(base + "/api/state")[2])
    assert [i["label"]["outcome"] for i in state["items"]] == ["failure", "success"]


@pytest.mark.parametrize(
    "body, status",
    [
        ({"episode_id": "e0", "outcome": "maybe"}, 400),
        ({"episode_id": "e0", "outcome": "failure", "failure_type": "exploded"}, 400),
        ({"episode_id": "other", "outcome": "success"}, 404),
    ],
)
def test_bad_labels_are_rejected(server, ws, body, status):
    base, _ = server
    assert post(base + "/api/label", body)[0] == status
    assert not [lb for lb in ws.labels() if lb.labeller == "kevin"]


def test_round_queue_follows_propose_labels(ws):
    with pytest.raises(ValueError, match="propose-labels"):
        round_queue(ws)
    ws.add_episodes([Episode(f"r{i}", "t", "p") for i in range(10)])
    ws.add_verdicts([Verdict(f"r{i}", "j", passed=i % 2 == 0, score=0.3 + 0.04 * i) for i in range(10)])
    prop = propose_labels(ws, Scope("p"), budget=4, seed=1)
    q = round_queue(ws)
    assert q.title == f"round {prop.round_id}" and sorted(q.episode_ids) == sorted(prop.episode_ids)
    with pytest.raises(ValueError):
        round_queue(ws, 99)


def test_disputed_queue_orders_by_how_many_judges_disagree(ws):
    from grader_engine.labelling import disputed_queue

    ws.add_episodes([Episode(i, "t", "p") for i in ("a", "b", "c", "d")])
    ws.add_labels([Label(i, False, "dataset") for i in ("a", "b", "c")])
    ws.add_verdicts(
        [
            Verdict("a", "j1", passed=True, score=0.8),
            Verdict("b", "j1", passed=True, score=0.8),
            Verdict("b", "j2", passed=True, score=0.7),
            Verdict("c", "j1", passed=False, score=0.1),
            Verdict("d", "j1", passed=True, score=0.9),
        ]
    )
    q = disputed_queue(ws, Scope("p"))
    assert q.episode_ids == ["b", "a"]
    ws.add_labels([Label("a", True, "kevin"), Label("b", True, "kevin")])
    with pytest.raises(ValueError, match="against its label"):
        disputed_queue(ws, Scope("p"))
