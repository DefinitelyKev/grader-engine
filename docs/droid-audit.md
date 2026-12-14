# Auditing DROID's success labels (14 Dec 2026)

## Summary

DROID (`lerobot/droid_1.0.1`, 95,658 teleoperated Franka episodes) marks 78,864 episodes as successful. This audit measures how many of those really succeeded. A random sample of 400 recorded successes was judged by Claude Sonnet from two cameras; human labels on 150 of them will turn the judge's verdicts into a corrected rate with a confidence interval.

Before any human labels, the judge fails **48 of the 400 recorded successes (12%)**. Some look like real mislabels, for example episode 62904, where the apple ends in the wooden tray instead of the green bowl. Others are judge uncertainty from small, sparse frames. The judge never passed a frozen clip (0 of 60) and passed 1 of 60 clips cut at 30% of their length, so it is watching rather than guessing.

The 12% is not the answer. It is the judge's view, and the judge is wrong sometimes. The answer comes from labelling round 1 (150 episodes, chosen at random), after which `estimate` reports the corrected rate.

## What is being measured

The quantity is the share of DROID episodes labelled `is_episode_successful = true` whose task was actually completed, judged against the episode's own language instruction. A dataset label is a claim to be checked, not ground truth: the episodes were imported with `--audit-labels`, which keeps DROID's claim as the attribute `dataset_outcome` and never shows it to labellers.

Only recorded successes are audited. DROID's failed episodes mostly have no instruction (172 of the 173 failures in the first data file have an empty task), so there is nothing to judge them against.

## The sample is two-stage, over 8 random video files

DROID's video is packed into files of about 350 episodes each, and each camera has its own file sequence. Downloading whole files is the only practical way in, so the sample is:

1. Choose 8 of the 302 exterior-camera video files at random (seed 0): files 20, 132, 155, 197, 207, 215, 248 and 261 in chunk 0.
2. In those files, keep the episodes that DROID marks successful and that have a non-empty instruction: 1,965 of 2,522.
3. Sample 400 of the 1,965 uniformly at random.
4. Download the wrist-camera files that hold those 400 (12 more files) and the 12 data files.

`scripts/droid_audit_prepare.py --out .data/droid --files 8 --n 400 --seed 0` does all of this and writes `sample.json` with the chosen files and episode indices. The download is about 13 GB.

The confidence interval from `estimate` covers the 1,965 eligible episodes in the 8 files. Generalising to all of DROID adds between-file variation that the interval does not include. That variation looks small: the judge's failure rate per file ranges from 9% to 16% (5 to 9 failures in 43 to 56 episodes per file).

## The judge

| Setting | Value |
| --- | --- |
| Model | Claude Sonnet, headless through Claude Code on the Max plan |
| Cameras | `exterior_1_left` and `wrist_left`, 180x320 at 15 fps |
| Frames | 6 per camera, evenly spaced from the first frame to the last, tiled into one image per camera (`--grid`) |
| Prompt | the engine's robot prompt, with DROID's instruction as the task |
| Calls | 400 real and 120 null, no errors, median 6.7 s, Claude Code's API-equivalent cost $0.09 each ($36 in total, covered by the plan) |

The grid and `--strict-mcp-config` came out of this run. The first calls cost $1.00 each because Claude Code loaded every MCP server; see `GOTCHAS.md`.

## Results before human labels

| Episodes | Judged | Judge passed | Judge failed |
| --- | --- | --- | --- |
| Recorded successes | 400 | 352 (88%) | 48 (12%) |
| Null: first frame repeated | 60 | 0 | 60 |
| Null: cut at 30% of the episode | 60 | 1 | 59 |

The one cut clip the judge passed is episode 42018, "Remove one square of tissue from the pink tissue box and place it on the table": the 30% cut is 3.5 s into an 11.7 s episode, and the tissue may already be on the table by then.

The judge's failure types for the 48: incomplete 31, placement miss 8, approach miss 4, wrong object 3, grasp miss 2. Multi-step instructions fail more often: 7 of the 29 instructions with "then" or a comma (24%), against 12% overall.

Reading the 48 reasons, they fall into three groups:

- **Likely real failures**, stated with low scores: an apple released into a wooden tray instead of the green bowl (62904, score 0.02), a cloth left beside the bowl it should cover (65874), a cup still full of beans after "pour the contents into the bowl" (49382).
- **Partial completion of multi-step tasks**: bottles left on the counter after "put the bottles in the bag" (42165), markers still in the box (42224).
- **Judge uncertainty**: switches, dials and taps where 6 frames at 180x320 cannot show a state change (78884 "turn on the desk lamp", 49459 "turn the top dial"). These are the cases where the judge is most likely wrong and a person watching the video is most needed.

A few instructions are garbled ("Open the drawer and pot a lid on the drawer", 6659), which makes "success" itself unclear. Labellers should judge the evident intent and say so in the notes.

## Next: label round 1

Round 1 holds 150 of the 400 episodes, chosen uniformly at random (inclusion probability 0.375 each): the engine chooses uniformly while no labels exist. 19 of the 150 are judge failures.

```bash
grader-engine --ws runs/droid-audit label --labeller kevin
grader-engine --ws runs/droid-audit estimate --policy droid-teleop --judge claude-sonnet-f6-observation.images.exterior_1_left+observation.images.wrist_left-grid
```

The label page plays both cameras at full frame rate. Judge the instruction as written (or its evident intent when garbled). S marks success and F failure, with a failure type. Labels save as you go, so `estimate` can be run at any point. A second round from `propose-labels` then targets the episodes where the judge is least reliable.

## Reproduce

```bash
python scripts/droid_audit_prepare.py --out .data/droid --files 8 --n 400 --seed 0
grader-engine --ws runs/droid-audit init
grader-engine --ws runs/droid-audit import-lerobot .data/droid --policy droid-teleop --name droid \
  --episodes "$(python -c "import json;print(','.join(map(str,json.load(open('.data/droid/sample.json'))['episodes'])))")" \
  --no-download --audit-labels
J=observation.images.exterior_1_left,observation.images.wrist_left
grader-engine --ws runs/droid-audit judge --claude --model sonnet --frames 6 --grid --cameras $J --workers 3
grader-engine --ws runs/droid-audit null-test --policy droid-teleop --transforms truncate,static --limit 60 --any-parent
grader-engine --ws runs/droid-audit judge --claude --model sonnet --frames 6 --grid --cameras $J --kind null --workers 3
grader-engine --ws runs/droid-audit propose-labels --policy droid-teleop \
  --judge claude-sonnet-f6-observation.images.exterior_1_left+observation.images.wrist_left-grid --budget 150 --seed 0
```

`runs/` and `.data/` are not committed.
