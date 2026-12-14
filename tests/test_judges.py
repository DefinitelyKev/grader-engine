from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from grader_engine.judges import (
    BILLING_KEYS,
    CommandJudge,
    claude_judge,
    episode_frames,
    extract_frames,
    make_null_episodes,
    null_episode,
    parse_verdict,
    run_judge,
    tile_frames,
)
from grader_engine.types import Episode, Label, Scope

from .conftest import SO101

FAKE_JUDGE = r"""
import json, os, sys
prompt = sys.stdin.read()
if "FAIL-ME" in prompt:
    sys.exit(3)
print(json.dumps({
    "passed": "pick" in prompt,
    "score": 0.9 if "pick" in prompt else 0.2,
    "failure_type": "grasp_miss",
    "rationale": "billing key visible" if os.environ.get("ANTHROPIC_API_KEY") else "no billing key",
}))
"""


@pytest.fixture
def fake_judge(tmp_path: Path) -> CommandJudge:
    script = tmp_path / "judge.py"
    script.write_text(FAKE_JUDGE)
    return CommandJudge("fake", [sys.executable, str(script)], prompt="Task: {task}", drop_env=BILLING_KEYS)


@pytest.mark.parametrize(
    "text, passed, score",
    [
        ('{"passed": true, "score": 0.8}', True, 0.8),
        ('{"success": false, "confidence_success": 0.1, "failure_type": "stall"}', False, 0.1),
        (
            '{"type": "result", "is_error": false, "total_cost_usd": 0.01, "structured_output": {"passed": true, "score": 0.7}}',
            True,
            0.7,
        ),
        ('Here is my verdict:\n```json\n{"passed": false, "score": 0.3}\n```', False, 0.3),
        ('[{"type": "system"}, {"type": "result", "result": "{\\"passed\\": true}"}]', True, None),
    ],
)
def test_parse_verdict_formats(text, passed, score):
    v = parse_verdict(text)
    assert v.passed is passed and v.score == score


def test_parse_verdict_keeps_failure_type_only_on_failures_and_reads_cost():
    v = parse_verdict(
        '{"type": "result", "total_cost_usd": 0.02, "structured_output": {"passed": true, "failure_type": "stall"}}'
    )
    assert v.failure_type is None and v.cost_usd == pytest.approx(0.02)


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '{"passed": "yes"}',
        '{"passed": true, "score": 1.5}',
        '{"type": "result", "is_error": true, "result": "rate limited"}',
    ],
)
def test_parse_verdict_rejects_bad_output(text):
    with pytest.raises(ValueError):
        parse_verdict(text)


def test_command_judge_runs_records_errors_and_skips_done(ws, fake_judge, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-reach-the-judge")
    ws.add_episodes([Episode("e1", "pick the cube", "p"), Episode("e2", "stack", "p"), Episode("e3", "FAIL-ME", "p")])
    summary = run_judge(ws, fake_judge, ws.episodes(Scope("p")), workers=2)
    assert summary.judged == 2 and set(summary.errors) == {"e3"} and "exit 3" in summary.errors["e3"]
    verdicts = {v.episode_id: v for v in ws.verdicts("fake")}
    assert verdicts["e1"].passed and not verdicts["e2"].passed
    assert verdicts["e2"].failure_type == "grasp_miss" and verdicts["e1"].failure_type is None
    assert all(v.rationale == "no billing key" for v in verdicts.values())
    assert verdicts["e1"].latency_s is not None
    again = run_judge(ws, fake_judge, ws.episodes(Scope("p")))
    assert again.skipped == 2 and again.judged == 0


def test_claude_judge_is_headless_schema_bound_and_off_api_billing():
    j = claude_judge("sonnet", n_frames=6, cameras=["observation.images.up"])
    cmd = j.command
    assert cmd[:2] == ["claude", "-p"] and "--json-schema" in cmd and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--tools") + 1] == "Read"
    assert set(BILLING_KEYS) <= set(j.drop_env)
    assert j.name == "claude-sonnet-f6-observation.images.up"
    agent = claude_judge(agent=True)
    assert agent.command[agent.command.index("--tools") + 1] == "" and "{transcript}" in agent.prompt


def test_claude_judge_skips_mcp_servers_and_names_grid_variants():
    j = claude_judge("sonnet", n_frames=6, cameras=["cam"], grid=True)
    assert "--strict-mcp-config" in j.command and j.grid
    assert j.name == "claude-sonnet-f6-cam-grid"
    assert not claude_judge(agent=True, grid=True).grid


def test_tile_frames_builds_one_numbered_grid(tmp_path):
    video = _two_episode_video(tmp_path / "v.mp4")
    frames = extract_frames(video, 0.0, 2.0, 5, tmp_path / "f", "c")
    sheet = tile_frames(frames, tmp_path / "f" / "c_grid.jpg", cols=3)
    from PIL import Image

    img = Image.open(sheet)
    assert img.size == (3 * 64, 2 * 48)
    assert _red(sheet) and img.convert("RGB").getpixel((64 + 32, 48 + 24))[2] > 100
    single = Image.open(tile_frames(frames[:1], tmp_path / "f" / "one.jpg"))
    assert single.size == (64, 48)


def test_grid_prompt_lists_one_image_per_camera(ws, tmp_path):
    video = _two_episode_video(tmp_path / "v.mp4")
    refs = {cam: {"path": str(video), "from_s": 0.0, "to_s": 2.0} for cam in ("front", "wrist")}
    e = Episode("ep", "pick", "p", artifacts={"videos": refs})
    prompt, _ = claude_judge("sonnet", n_frames=4, grid=True).render(ws, e)
    assert prompt.count("_grid.jpg") == 2 and "numbered left to right" in prompt
    plain, _ = claude_judge("sonnet", n_frames=4).render(ws, e)
    assert "_grid.jpg" not in plain and plain.count(".jpg") == 8


def test_agent_prompt_reads_a_transcript_file(ws, tmp_path):
    transcript = tmp_path / "t.txt"
    transcript.write_text("user: refund please\nagent: done")
    e = Episode("a", "refund", "agent", artifacts={"transcript": str(transcript)})
    prompt, _ = claude_judge(agent=True).render(ws, e)
    assert "agent: done" in prompt and "refund" in prompt


def _two_episode_video(path: Path) -> Path:
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(60):
            colour = (220, 20, 20) if i < 30 else (20, 20, 220)
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), colour, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def _red(path: Path) -> bool:
    from PIL import Image

    r, _, b = Image.open(path).convert("RGB").getpixel((32, 24))
    return r > b


def test_frames_stop_before_the_next_episode(tmp_path):
    video = _two_episode_video(tmp_path / "v.mp4")
    frames = extract_frames(video, 0.0, 1.0, 4, tmp_path / "f", "c")
    assert len(frames) == 4
    assert all(_red(p) for p, _ in frames)
    assert frames[-1][1] == pytest.approx(29 / 30, abs=1e-3)
    second = extract_frames(video, 1.0, 2.0, 3, tmp_path / "g", "c")
    assert not any(_red(p) for p, _ in second)


def test_episode_frames_cache_and_null_views(ws, tmp_path):
    video = _two_episode_video(tmp_path / "v.mp4")
    ref = {"path": str(video), "from_s": 0.0, "to_s": 1.0}
    e = Episode("ep", "pick", "p", artifacts={"videos": {"cam": ref}})
    first = episode_frames(ws, e, n=4)["cam"]
    assert episode_frames(ws, e, n=4)["cam"] == first
    truncated = null_episode(e, "truncate", fraction=0.5)
    late = episode_frames(ws, truncated, n=3)["cam"]
    assert late[-1][1] < 0.5
    static = episode_frames(ws, null_episode(e, "static"), n=5)["cam"]
    assert len({p for p, _ in static}) == 1


def test_null_episodes_are_labelled_failures_by_construction(ws):
    ref = ws.save_trajectory("ok", np.zeros((50, 6)), 30)
    parent = Episode("ok", "pick the cube", "p", features={"n_frames": 50.0}, artifacts={"trajectory": ref})
    ws.add_episodes([parent, Episode("bad", "pick the cube", "p")])
    ws.add_labels([Label("ok", True, "kevin"), Label("bad", False, "kevin")])
    made = make_null_episodes(ws, Scope("p"), ["truncate", "static", "task_swap"], decoy_task="open the drawer")
    assert {e.kind for e in made} == {"null:truncate-0.3", "null:static", "null:task_swap"}
    assert all(e.parent_id == "ok" for e in made)
    gold = ws.gold_labels()
    assert all(gold[e.id].passed is False and gold[e.id].labeller == "construction" for e in made)
    trunc = next(e for e in made if "truncate" in e.kind)
    assert ws.load_trajectory(trunc).shape[0] == 15
    swap = next(e for e in made if "task_swap" in e.kind)
    assert swap.artifacts["judge_task"] == "open the drawer"
    assert ws.episodes(Scope("p")) == [ws.episode("bad"), ws.episode("ok")]
    with pytest.raises(ValueError):
        null_episode(parent, "task_swap")
    with pytest.raises(ValueError):
        null_episode(parent, "mirror")


def test_null_episode_limit_spreads_parents_across_the_scope(ws):
    ws.add_episodes([Episode(f"e{i:02d}", "pick", "p") for i in range(10)])
    made = make_null_episodes(ws, Scope("p"), ["static"], only_successes=False, limit=3)
    assert [e.parent_id for e in made] == ["e00", "e03", "e06"]
    everything = make_null_episodes(ws, Scope("p"), ["truncate"], only_successes=False, limit=50)
    assert len(everything) == 10


@pytest.mark.real_data
@pytest.mark.skipif(not (SO101 / "meta" / "info.json").exists(), reason="SO-101 dataset not downloaded")
def test_real_so101_last_frame_belongs_to_its_own_episode(ws):
    from grader_engine.adapters import import_lerobot

    import_lerobot(ws, str(SO101), "teleop", name="so101", episodes=[3], outcome="success", download=False)
    e = ws.episodes(Scope("teleop"))[0]
    frames = episode_frames(ws, e, n=6, cameras=["observation.images.up"])["observation.images.up"]
    to_s = e.artifacts["videos"]["observation.images.up"]["to_s"]
    assert frames[-1][1] == pytest.approx(to_s - 1 / 30, abs=1e-3)
    assert json.loads((frames[0][0].parent / "cam0_6.json").read_text())[0][0] == frames[0][0].name
