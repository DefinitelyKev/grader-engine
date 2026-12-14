from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..store import Workspace
from ..types import Episode
from .base import JudgeResult, parse_verdict
from .frames import episode_frames, tile_frames

ROBOT_PROMPT = """You are judging whether a robot completed a manipulation task.

Task given to the robot: "{task}"

Below are {n_frames} frames per camera, in time order, from the start to the end of the episode.
Open every image with the Read tool before deciding.

{frames}

Decide whether the task was fully completed by the final frame. Judge only what the images show.
If it failed, pick the failure type that fits best from: {failure_types}.
Give `score` as your probability (0 to 1) that the task succeeded.
Reply with JSON only: {"passed": true|false, "score": 0.0-1.0, "failure_type": "...", "rationale": "one sentence"}"""

AGENT_PROMPT = """You are judging whether an AI agent completed its task.

Task given to the agent: "{task}"

Transcript:
{transcript}

Decide whether the task was fully and correctly completed. If it failed, pick the failure type from:
{failure_types}. Give `score` as your probability (0 to 1) that the task succeeded.
Reply with JSON only: {"passed": true|false, "score": 0.0-1.0, "failure_type": "...", "rationale": "one sentence"}"""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "failure_type": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["passed", "score", "rationale"],
}

PLACEHOLDERS = ("task", "n_frames", "frames", "transcript", "failure_types")


def fill_prompt(template: str, values: dict[str, str]) -> str:
    """Substitute {task}, {frames} and the other placeholders, leaving every other brace alone so a prompt
    can show the judge a literal JSON reply."""
    for key in PLACEHOLDERS:
        template = template.replace("{" + key + "}", values.get(key, ""))
    return template


# Keys that would switch a headless Claude Code run from the Max plan to pay-per-use API billing.
BILLING_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


@dataclass
class CommandJudge:
    """A judge that runs any command: the prompt goes to stdin, a JSON verdict comes back on stdout."""

    name: str
    command: list[str]
    version: str = "1"
    prompt: str = ROBOT_PROMPT
    n_frames: int = 8
    cameras: list[str] | None = None
    timeout_s: float = 300.0
    drop_env: tuple[str, ...] = ()
    failure_types: list[str] = field(default_factory=list)
    grid: bool = False

    def render(self, ws: Workspace, episode: Episode) -> tuple[str, Path]:
        task = episode.artifacts.get("judge_task", episode.task)
        types = ", ".join(self.failure_types or sorted(ws.taxonomy))
        frames = episode_frames(ws, episode, self.n_frames, self.cameras) if episode.artifacts.get("videos") else {}
        lines = []
        for cam, items in frames.items():
            if self.grid:
                sheet = tile_frames(items, items[0][0].with_name(items[0][0].stem.rsplit("_", 1)[0] + "_grid.jpg"))
                times = ", ".join(f"{t:.2f}s" for _, t in items)
                lines.append(
                    f"Camera {cam}: one image holding all {len(items)} frames, numbered left to right then top to "
                    f"bottom, at t = {times}:"
                )
                lines.append(f"- {sheet.resolve()}")
            else:
                lines.append(f"Camera {cam}:")
                lines.extend(f"- t={t:6.2f}s: {path.resolve()}" for path, t in items)
        workdir = next(iter(frames.values()))[0][0].parent if frames else ws.root
        transcript = episode.artifacts.get("transcript", "")
        if isinstance(transcript, str) and transcript and Path(transcript).is_file():
            transcript = Path(transcript).read_text(encoding="utf-8")
        values = {
            "task": task,
            "n_frames": str(self.n_frames),
            "frames": "\n".join(lines),
            "transcript": transcript,
            "failure_types": types,
        }
        return fill_prompt(self.prompt, values), workdir

    def prepare(self, ws: Workspace, episode: Episode) -> tuple[str, Path]:
        return self.render(ws, episode)

    def run(self, prepared: tuple[str, Path]) -> JudgeResult:
        prompt, workdir = prepared
        exe = shutil.which(self.command[0]) or self.command[0]
        env = {k: v for k, v in os.environ.items() if k not in self.drop_env}
        started = time.monotonic()
        proc = subprocess.run(
            [exe, *self.command[1:]],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout_s,
            cwd=workdir,
            env=env,
        )
        elapsed = time.monotonic() - started
        if proc.returncode != 0:
            raise RuntimeError(f"exit {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        result = parse_verdict(proc.stdout)
        result.latency_s = elapsed
        return result


def claude_judge(
    model: str = "sonnet",
    n_frames: int = 8,
    cameras: list[str] | None = None,
    agent: bool = False,
    grid: bool = False,
) -> CommandJudge:
    """Claude as a judge through headless Claude Code, on the signed-in plan rather than API billing.

    MCP servers are skipped (`--strict-mcp-config`): a judge needs none, and their tool lists cost tokens.
    """
    command = [
        "claude",
        "-p",
        "--output-format",
        "json",
        "--model",
        model,
        "--json-schema",
        json.dumps(VERDICT_SCHEMA),
        "--tools",
        "" if agent else "Read",
        "--permission-mode",
        "dontAsk",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--disable-slash-commands",
    ]
    if not agent:
        command += ["--allowedTools", "Read"]
    cams = "all" if cameras is None else "+".join(cameras)
    return CommandJudge(
        name=f"claude-{model}" + ("" if agent else f"-f{n_frames}-{cams}" + ("-grid" if grid else "")),
        grid=grid and not agent,
        command=command,
        version="1",
        prompt=AGENT_PROMPT if agent else ROBOT_PROMPT,
        n_frames=n_frames,
        cameras=cameras,
        drop_env=BILLING_KEYS,
    )
