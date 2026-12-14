from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..store import Workspace, _safe_name
from ..types import Episode


def clip_span(episode: Episode, ref: dict[str, Any]) -> tuple[float, float]:
    """The part of a video file that belongs to this episode, after any null transform."""
    start = float(ref.get("from_s") or 0.0)
    end = float(ref.get("to_s") or start)
    null = episode.artifacts.get("null_transform") or {}
    if null.get("type") == "truncate":
        end = start + (end - start) * float(null["fraction"])
    return start, end


def extract_frames(
    video: str | Path, start: float, end: float, n: int, out_dir: Path, prefix: str, max_width: int = 512
) -> list[tuple[Path, float]]:
    """Save `n` evenly spaced JPEG frames from `start` up to, not including, `end` seconds.

    `end` is exclusive, as LeRobot's `to_timestamp` is: in a video holding many episodes the frame at
    `end` already belongs to the next episode. Returns (path, seconds) pairs.
    """
    import av

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[tuple[Path, float]] = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        base = stream.time_base
        if base is None:
            raise ValueError(f"{video}: video stream has no time base")
        last = max(start, end - 1.0 / float(stream.average_rate or 30))
        targets = [start + (last - start) * i / max(n - 1, 1) for i in range(n)]
        container.seek(int(max(start - 1.0, 0) / base), stream=stream, any_frame=False, backward=True)
        i = 0
        prev, prev_t = None, start
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * base)
            prev, prev_t = frame, t
            while i < len(targets) and t >= targets[i] - 1e-6:
                saved.append((_save(frame, out_dir / f"{prefix}_{i:02d}.jpg", max_width), t))
                i += 1
            if i >= len(targets):
                break
        while i < len(targets) and prev is not None:
            saved.append((_save(prev, out_dir / f"{prefix}_{i:02d}.jpg", max_width), prev_t))
            i += 1
    return saved


def _save(frame: Any, path: Path, max_width: int) -> Path:
    img = frame.to_image()
    if img.width > max_width:
        img = img.resize((max_width, int(img.height * max_width / img.width)))
    img.save(path, quality=85)
    return path


def tile_frames(items: list[tuple[Path, float]], out_path: Path, cols: int = 3) -> Path:
    """One grid image of frames in reading order, each stamped with its number and time.

    A judge that reads one grid per camera makes one tool call instead of one per frame, at the same pixels.
    """
    from PIL import Image, ImageDraw

    if out_path.exists():
        return out_path
    imgs = [Image.open(p).convert("RGB") for p, _ in items]
    w, h = max(i.width for i in imgs), max(i.height for i in imgs)
    cols = min(cols, len(imgs))
    rows = -(-len(imgs) // cols)
    sheet = Image.new("RGB", (cols * w, rows * h), "black")
    draw = ImageDraw.Draw(sheet)
    for k, (img, (_, t)) in enumerate(zip(imgs, items)):
        x, y = (k % cols) * w, (k // cols) * h
        sheet.paste(img, (x, y))
        label = f"{k + 1}  t={t:.1f}s"
        draw.rectangle((x, y, x + 8 + 7 * len(label), y + 16), fill="black")
        draw.text((x + 4, y + 3), label, fill="white")
    sheet.save(out_path, quality=90)
    return out_path


def episode_frames(
    ws: Workspace, episode: Episode, n: int = 8, cameras: list[str] | None = None
) -> dict[str, list[tuple[Path, float]]]:
    """Frames for every chosen camera of an episode, cached under the workspace's frames folder.

    A `static` null episode repeats its first frame, so a judge that passes it is not watching.
    """
    videos = episode.artifacts.get("videos") or {}
    chosen = sorted(videos) if cameras is None else [c for c in cameras if c in videos]
    out_dir = ws.root / "frames" / _safe_name(episode.id)
    null = (episode.artifacts.get("null_transform") or {}).get("type")
    out: dict[str, list[tuple[Path, float]]] = {}
    for c, cam in enumerate(chosen):
        ref = videos[cam]
        start, end = clip_span(episode, ref)
        prefix = f"cam{c}_{n}"
        index = out_dir / f"{prefix}.json"
        if index.exists():
            out[cam] = [(out_dir / name, t) for name, t in json.loads(index.read_text())]
            continue
        if null == "static":
            first = extract_frames(ref["path"], start, start, 1, out_dir, prefix)
            out[cam] = [first[0]] * n
        else:
            out[cam] = extract_frames(ref["path"], start, end, n, out_dir, prefix)
        index.write_text(json.dumps([(p.name, t) for p, t in out[cam]]))
    return out
