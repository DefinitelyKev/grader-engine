from __future__ import annotations

import json
import mimetypes
import re
import shutil
import threading
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from .judges.frames import clip_span, episode_frames
from .store import Workspace
from .types import Label, Scope

N_FRAMES = 12
CHUNK = 1 << 20
RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


@dataclass
class Queue:
    """What the labeller works through: one round's chosen episodes, or every episode in a scope."""

    title: str
    episode_ids: list[str]


def round_queue(ws: Workspace, round_id: int | None = None) -> Queue:
    rounds = [r for r, _ in ws.rounds()]
    if not rounds:
        raise ValueError(
            "No labelling rounds yet. Run `propose-labels` first, or pass --policy to label a whole scope."
        )
    rid = rounds[-1] if round_id is None else round_id
    if rid not in rounds:
        raise ValueError(f"No labelling round {rid}; rounds are {rounds}")
    return Queue(f"round {rid}", ws.round_selection(rid))


def scope_queue(ws: Workspace, scope: Scope) -> Queue:
    ids = [e.id for e in ws.episodes(scope)]
    if not ids:
        raise ValueError(f"No episodes in {scope.describe()}")
    return Queue(scope.describe(), ids)


def disputed_queue(ws: Workspace, scope: Scope) -> Queue:
    """Episodes where a judge's verdict contradicts the current gold label, most contradicted first.

    Labels that came with a dataset are assumptions; these are the ones worth a person's look.
    """
    in_scope = {e.id for e in ws.episodes(scope)}
    gold = ws.gold_labels()
    against: dict[str, int] = {}
    for v in ws.verdicts():
        lb = gold.get(v.episode_id)
        if v.episode_id in in_scope and lb is not None and v.passed != lb.passed:
            against[v.episode_id] = against.get(v.episode_id, 0) + 1
    if not against:
        raise ValueError(f"No labelled episode in {scope.describe()} has a judge verdict against its label")
    ids = sorted(against, key=lambda e: (-against[e], e))
    return Queue(f"disputed labels in {scope.describe()}", ids)


class LabelServer:
    """A local web page for labelling episodes from video. Judge verdicts and other people's labels stay hidden,
    so the labeller is not anchored by what they are checking."""

    def __init__(self, root: Path, queue: Queue, labeller: str):
        self.root = root
        self.queue = queue
        self.labeller = labeller
        self.lock = threading.Lock()
        self.queued = set(queue.episode_ids)

    def open(self) -> Workspace:
        return Workspace.open(self.root)

    def state(self) -> dict[str, Any]:
        ws = self.open()
        try:
            mine = {lb.episode_id: lb for lb in ws.labels() if lb.labeller == self.labeller}
            items = []
            for eid in self.queue.episode_ids:
                e = ws.episode(eid)
                lb = mine.get(eid)
                items.append(
                    {
                        "id": eid,
                        "task": e.artifacts.get("judge_task", e.task),
                        "policy": e.policy,
                        "attributes": e.attributes,
                        "label": _label_dict(lb) if lb else None,
                    }
                )
            return {
                "title": self.queue.title,
                "labeller": self.labeller,
                "taxonomy": [{"name": k, **v} for k, v in ws.taxonomy.items()],
                "items": items,
            }
        finally:
            ws.close()

    def episode(self, eid: str) -> dict[str, Any]:
        ws = self.open()
        try:
            e = ws.episode(eid)
            frames = episode_frames(ws, e, N_FRAMES) if e.artifacts.get("videos") else {}
            cams = []
            for c, (cam, items) in enumerate(frames.items()):
                start, end = clip_span(e, e.artifacts["videos"][cam])
                cams.append(
                    {
                        "name": cam.removeprefix("observation.images."),
                        "video": f"/video?ep={quote(eid, safe="")}&cam={c}",
                        "from_s": start,
                        "to_s": end,
                        "frames": [
                            {"url": f"/frame?ep={quote(eid, safe="")}&cam={c}&i={i}", "t": t}
                            for i, (_, t) in enumerate(items)
                        ],
                    }
                )
            transcript = e.artifacts.get("transcript")
            if isinstance(transcript, str) and transcript and Path(transcript).is_file():
                transcript = Path(transcript).read_text(encoding="utf-8")
            return {
                "id": eid,
                "task": e.artifacts.get("judge_task", e.task),
                "attributes": e.attributes,
                "fps": e.artifacts.get("fps"),
                "cameras": cams,
                "transcript": transcript if isinstance(transcript, str) else None,
            }
        finally:
            ws.close()

    def frame_path(self, eid: str, cam: int, i: int) -> Path:
        ws = self.open()
        try:
            frames = list(episode_frames(ws, ws.episode(eid), N_FRAMES).values())
            return frames[cam][i][0]
        finally:
            ws.close()

    def video_path(self, eid: str, cam: int) -> Path:
        ws = self.open()
        try:
            videos = ws.episode(eid).artifacts.get("videos") or {}
            return Path(videos[sorted(videos)[cam]]["path"])
        finally:
            ws.close()

    def save(self, body: dict[str, Any]) -> dict[str, Any]:
        eid = body.get("episode_id")
        if eid not in self.queued:
            raise KeyError(f"episode {eid!r} is not in this queue")
        outcome = body.get("outcome")
        if outcome not in ("success", "failure"):
            raise ValueError("outcome must be 'success' or 'failure'")
        ws = self.open()
        try:
            ftype = body.get("failure_type") or None
            if outcome == "success":
                ftype = None
            elif ftype is not None and ftype not in ws.taxonomy:
                raise ValueError(f"failure type {ftype!r} is not in the taxonomy")
            step = body.get("failure_step")
            label = Label(
                episode_id=eid,
                passed=outcome == "success",
                labeller=self.labeller,
                failure_type=ftype,
                failure_step=int(step) if isinstance(step, (int, float)) and outcome == "failure" else None,
                notes=(str(body.get("notes") or "").strip() or None),
            )
            with self.lock:
                ws.add_labels([label])
            return _label_dict(label)
        finally:
            ws.close()


def _label_dict(lb: Label) -> dict[str, Any]:
    return {
        "outcome": "success" if lb.passed else "failure",
        "failure_type": lb.failure_type,
        "failure_step": lb.failure_step,
        "notes": lb.notes,
    }


def make_handler(app: LabelServer) -> type[BaseHTTPRequestHandler]:
    page = files("grader_engine").joinpath("static/label.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet: the terminal is for the labeller
            pass

        def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, data: Any) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        def _params(self) -> tuple[str, dict[str, str]]:
            url = urlparse(self.path)
            return url.path, {k: v[0] for k, v in parse_qs(url.query).items()}

        def do_GET(self) -> None:
            path, q = self._params()
            try:
                if path == "/":
                    return self._send(200, page, "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._json(200, app.state())
                eid = q.get("ep", "")
                if path in ("/api/episode", "/frame", "/video") and eid not in app.queued:
                    return self._error(404, "unknown episode")
                if path == "/api/episode":
                    return self._json(200, app.episode(eid))
                if path == "/frame":
                    frame = app.frame_path(eid, int(q["cam"]), int(q["i"]))
                    return self._send(200, frame.read_bytes(), "image/jpeg")
                if path == "/video":
                    return self._video(app.video_path(eid, int(q["cam"])))
                return self._error(404, "not found")
            except (KeyError, IndexError, ValueError) as exc:
                return self._error(400, str(exc))
            except OSError as exc:
                return self._error(500, f"{type(exc).__name__}: {exc}")

        do_HEAD = do_GET

        def do_POST(self) -> None:
            path, _ = self._params()
            if path != "/api/label":
                return self._error(404, "not found")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                return self._json(200, {"label": app.save(body)})
            except KeyError as exc:
                return self._error(404, str(exc.args[0]) if exc.args else "not found")
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error(400, str(exc))

        def _video(self, path: Path) -> None:
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "video/mp4"
            m = RANGE.match(self.headers.get("Range", ""))
            if not m:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if self.command != "HEAD":
                    with path.open("rb") as f:
                        shutil.copyfileobj(f, self.wfile, CHUNK)
                return None
            first, last = m.groups()
            if first:
                start = int(first)
                end = min(int(last) if last else start + CHUNK - 1, size - 1)
            else:
                start, end = max(size - int(last or 0), 0), size - 1
            if start >= size or start > end:
                return self._send(
                    HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", ctype, {"Content-Range": f"bytes */{size}"}
                )
            with path.open("rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self._send(
                HTTPStatus.PARTIAL_CONTENT,
                body,
                ctype,
                {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}"},
            )

    return Handler


def serve(app: LabelServer, port: int = 8765) -> ThreadingHTTPServer:
    """A server bound to this machine only; call `serve_forever()` on it."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
