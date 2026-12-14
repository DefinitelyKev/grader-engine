"""Download a random sample of DROID episodes recorded as successful, for the success-label audit.

DROID's video is packed into 500 MB files of about 350 episodes each, so the sample is two-stage:
pick video files at random, then sample episodes recorded as successful (with a task instruction)
uniformly from those files. The estimate covers the episodes in the chosen files.

Usage: python scripts/droid_audit_prepare.py --out .data/droid --files 8 --n 400 --seed 0
Writes <out>/sample.json with the chosen episode indices, and downloads only the files they need.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

REPO = "lerobot/droid_1.0.1"
CAMERAS = ("observation.images.exterior_1_left", "observation.images.wrist_left")
SUCCESS = "stats/is_episode_successful/max"


def episode_table(root: Path) -> list[dict]:
    rows: list[dict] = []
    for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        names = pq.read_schema(f).names
        cols = [c for c in names if not c.startswith("stats/") or c == SUCCESS]
        rows.extend(pq.read_table(f, columns=cols).to_pylist())
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", type=int, default=8, help="video files to sample from")
    ap.add_argument("--n", type=int, default=400, help="episodes to sample")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    snapshot_download(
        REPO, repo_type="dataset", local_dir=args.out, allow_patterns=["meta/*", "meta/**/*", "README.md"]
    )
    rows = episode_table(args.out)

    def video_file(r: dict, key: str = CAMERAS[0]) -> tuple[int, int]:
        return int(r[f"videos/{key}/chunk_index"]), int(r[f"videos/{key}/file_index"])

    def eligible(r: dict) -> bool:
        succ = r.get(SUCCESS)
        succ = succ[0] if isinstance(succ, list) else succ
        task = (r.get("tasks") or [""])[0]
        return bool(succ) and bool(str(task).strip())

    files = sorted({video_file(r) for r in rows})
    rng = random.Random(args.seed)
    chosen_files = sorted(rng.sample(files, args.files))
    pool = [r for r in rows if video_file(r) in set(chosen_files) and eligible(r)]
    in_files = [r for r in rows if video_file(r) in set(chosen_files)]
    sample = sorted(rng.sample(pool, min(args.n, len(pool))), key=lambda r: int(r["episode_index"]))

    data_files = sorted({(int(r["data/chunk_index"]), int(r["data/file_index"])) for r in sample})
    patterns = [f"data/chunk-{c:03d}/file-{f:03d}.parquet" for c, f in data_files]
    # Each camera is packed into its own files, so download whichever file holds each sampled episode.
    video_files = sorted({(k, *video_file(r, k)) for k in CAMERAS for r in sample})
    patterns += [f"videos/{k}/chunk-{c:03d}/file-{f:03d}.mp4" for k, c, f in video_files]
    snapshot_download(REPO, repo_type="dataset", local_dir=args.out, allow_patterns=patterns)

    summary = {
        "repo": REPO,
        "seed": args.seed,
        "cameras": list(CAMERAS),
        "total_episodes": len(rows),
        "total_video_files": len(files),
        "video_files": [list(cf) for cf in chosen_files],
        "downloaded_video_files": len(video_files),
        "episodes_in_files": len(in_files),
        "recorded_success_in_files": sum(1 for r in in_files if eligible(r)),
        "sampled": len(sample),
        "episodes": [int(r["episode_index"]) for r in sample],
    }
    (args.out / "sample.json").write_text(json.dumps(summary, indent=1))
    print({k: v for k, v in summary.items() if k != "episodes"})


if __name__ == "__main__":
    main()
