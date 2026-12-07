from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from grader_engine.cli import main
from grader_engine.report import to_html

FAKE = "import json, sys; p = sys.stdin.read(); print(json.dumps({'passed': 'bin' in p, 'score': 0.7}))"


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A simulated workspace taken through two labelling rounds per checkpoint with the CLI alone."""
    root = tmp_path_factory.mktemp("cli")
    ws = str(root / "ws")
    assert main(["--ws", ws, "simulate", "--n", "200", "--seed", "3"]) == 0
    for policy in ("ckpt-a", "ckpt-b"):
        for r in range(2):
            sheet = str(root / f"{policy}-{r}.csv")
            assert (
                main(
                    [
                        "--ws",
                        ws,
                        "propose-labels",
                        "--policy",
                        policy,
                        "--budget",
                        "40",
                        "--out",
                        sheet,
                        "--seed",
                        str(r),
                    ]
                )
                == 0
            )
            assert main(["--ws", ws, "simulate-label", sheet]) == 0
            assert main(["--ws", ws, "import-labels", sheet, "--labeller", "kevin"]) == 0
    return root


def _json(capsys, argv: list[str]):
    capsys.readouterr()
    assert main(argv) == 0
    return json.loads(capsys.readouterr().out)


def test_estimate_json_covers_the_truth(demo, capsys):
    ws = str(demo / "ws")
    truth = json.loads((demo / "ws" / "truth.json").read_text())["expected"]
    out = _json(capsys, ["--ws", ws, "estimate", "--policy", "ckpt-a", "--json"])
    e = out["estimate"]
    assert e["n_labels"] == 80 and out["design"] == "active"
    assert e["ci_low"] <= truth["ckpt-a"] <= e["ci_high"]


def test_text_commands_run(demo, capsys):
    ws = str(demo / "ws")
    for argv in (
        ["status"],
        ["audit", "--policy", "ckpt-a"],
        ["analyze", "--policy", "ckpt-a"],
        ["recommend", "--policy", "ckpt-a"],
    ):
        assert main(["--ws", ws, *argv]) == 0
    out = capsys.readouterr().out
    assert "ckpt-a" in out and "vlm-a@1: " in out and "false accept" in out
    assert "[fix-judge]" in out and "group " in out and "onset stages" in out


def test_suite_and_gate_exit_codes(demo, capsys):
    ws = str(demo / "ws")
    assert main(["--ws", ws, "suite", "--policy", "ckpt-a"]) == 0
    forward = main(["--ws", ws, "gate", "--baseline", "ckpt-a", "--candidate", "ckpt-b"])
    backward = main(["--ws", ws, "gate", "--baseline", "ckpt-b", "--candidate", "ckpt-a"])
    assert forward in (0, 2) and backward in (1, 2) and (forward, backward) != (2, 2)
    out = _json(capsys, ["--ws", ws, "compare", "--baseline", "ckpt-a", "--candidate", "ckpt-b", "--json"])
    assert out["decision"] in ("improved", "inconclusive")


def test_reports_in_three_formats(demo):
    ws = str(demo / "ws")
    for name in ("r.html", "r.md", "r.json"):
        assert (
            main(["--ws", ws, "report", "--policy", "ckpt-b", "--baseline", "ckpt-a", "--out", str(demo / name)]) == 0
        )
    md = (demo / "r.md").read_text(encoding="utf-8")
    for heading in (
        "## Success rate",
        "## Judges",
        "## Failures",
        "## What to do next",
        "## Gate against the baseline",
    ):
        assert heading in md
    html = (demo / "r.html").read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "<table>" in html and "<h2>Judges</h2>" in html
    data = json.loads((demo / "r.json").read_text(encoding="utf-8"))
    assert {"estimate", "audits", "analysis", "recommendations", "gate"} <= set(data)


def test_html_escapes_untrusted_text():
    html = to_html("# Report\n\n- <script>alert(1)</script> **bold**\n")
    assert "<script>" not in html and "&lt;script&gt;" in html and "<strong>bold</strong>" in html


def test_command_judge_null_test_and_jsonl_through_the_cli(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    assert main(["--ws", ws, "simulate", "--n", "20"]) == 0
    sheet = str(tmp_path / "s.csv")
    assert main(["--ws", ws, "propose-labels", "--policy", "ckpt-a", "--budget", "20", "--out", sheet]) == 0
    assert main(["--ws", ws, "simulate-label", sheet]) == 0
    assert main(["--ws", ws, "import-labels", sheet, "--labeller", "kevin"]) == 0
    script = tmp_path / "judge.py"
    script.write_text(FAKE)
    cmd = f'"{sys.executable}" "{script}"'
    assert (
        main(
            [
                "--ws",
                ws,
                "judge",
                "--policy",
                "ckpt-a",
                "--command",
                cmd,
                "--name",
                "fake",
                "--prompt-file",
                str(script),
            ]
        )
        == 0
    )
    assert main(["--ws", ws, "null-test", "--policy", "ckpt-a", "--transforms", "static", "--limit", "3"]) == 0
    assert main(["--ws", ws, "judge", "--policy", "ckpt-a", "--kind", "null", "--command", cmd, "--name", "fake"]) == 0
    out = capsys.readouterr().out
    assert "fake@1: judged 20" in out and "Created 3 null episodes" in out
    assert main(["--ws", ws, "export-jsonl", str(tmp_path / "all.jsonl")]) == 0
    ws2 = str(tmp_path / "ws2")
    assert main(["--ws", ws2, "init"]) == 0
    assert main(["--ws", ws2, "import-jsonl", str(tmp_path / "all.jsonl"), "--system", "robot"]) == 0
    assert "Imported 83 episodes" in capsys.readouterr().out


def test_judge_needs_a_judge_and_errors_exit_2(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    assert main(["--ws", ws, "init"]) == 0
    assert main(["--ws", ws, "judge"]) == 2
    assert main(["--ws", ws, "estimate", "--policy", "nobody"]) == 2
    assert main(["--ws", str(tmp_path / "missing"), "status"]) == 2
    assert "init" in capsys.readouterr().err
