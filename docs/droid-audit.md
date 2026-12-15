# Auditing DROID's success labels (14 Dec 2026)

## Summary

DROID (`lerobot/droid_1.0.1`, 95,658 teleoperated Franka episodes) marks 78,864 episodes as successful. This audit measures how many of those really succeeded. A random sample of 400 recorded successes was judged by Claude Sonnet from two cameras, and a person labelled 190 of them in two rounds.

**About 6% of DROID's recorded successes are failures.** The corrected success rate among recorded successes is 93.6% (95% CI 89% to 96%), so the false-success rate is 6.4% (3.7% to 10.7%). Scaled to DROID's 78,864 recorded successes, that is roughly 5,000 episodes (2,950 to 8,400) labelled successful that are not. The interval covers the 8 sampled video files; see the sampling section.

The judge alone would have overstated the problem: it failed 12% of the 400. Against the human labels it is too strict, rejecting 23 of 174 real successes, mostly multi-step tasks it thought unfinished and switches or taps where 6 frames cannot show a state change. It caught 12 of the 16 real failures. It never passed a frozen clip (0 of 60) and passed 1 of 60 clips cut at 30% of their length, so it is watching rather than guessing.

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

The judge's reasons fall into three groups: real failures it stated with low scores, partial completion of multi-step tasks ("put the bottles in the bag" with bottles still on the counter), and switches, dials and taps where 6 frames at 180x320 cannot show a state change. Round 1 showed the second and third groups are mostly the judge being wrong.

A few instructions are garbled ("Open the drawer and pot a lid on the drawer", 6659), which makes "success" itself unclear. Labellers judge the evident intent and say so in the notes.

## Round 1: 150 human labels (15 Dec 2026)

Round 1 held 150 of the 400 episodes, chosen uniformly at random (inclusion probability 0.375 each), because the engine chooses uniformly while no labels exist. Kevin labelled them in the label page, watching both cameras at full frame rate, blind to DROID's claim and the judge's verdict.

| | Judge passed | Judge failed | Total |
| --- | --- | --- | --- |
| Human: success | 129 | 13 | 142 |
| Human: failure | 2 | 6 | 8 |

```text
Success: 94.8%  (95% CI 90% to 97%)  corrected
  labels only: 94.7% (90% to 97%)
  400 episodes, 150 labels; effective n 172; judge worth 17 labels
  judge raw: 88.0%
```

The 8 real failures:

| Episode | Instruction | What went wrong | Judge |
| --- | --- | --- | --- |
| 42161 | Remove the lid from the cooker | lid slipped back, still on the cooker | failed |
| 49345 | Pour the fries out of the black pot and onto the grey plate | a fry landed off the plate | failed |
| 49348 | Put three bottles in the cardboard box and put it in the colourless bowl | took bottles out of the box instead | failed |
| 6614 | Move the kettle in the sink to the right | never grasped the kettle | failed |
| 68390 | Remove the orange ring from the crate and put it on the pile of rings on the left | ring placed beside the pile | failed |
| 83037 | Move the bottle slightly near the sink | moved paper towels, not the bottle | failed |
| 62796 | Move the white mug forward | moved it towards the camera, not forward of the robot | passed (0.72) |
| 65837 | Use the silver spoon to stir the contents of the blue bowl closer to the edge | spoon slipped | passed (0.50) |

The two failures the judge passed are the hard kind: a direction relative to the robot rather than the camera, and a stir that sparse frames cannot show. Both came with middling scores (0.72, 0.50), which the corrected estimate uses.

With this few failures the judge adds little over the labels alone (it is worth 17 extra labels, and both estimates are 94.7% to 94.8%). Its value is in choosing what to label next: 6 of the 19 judge failures in round 1 were real failures (32%), against 2 of 131 judge passes (1.5%).

Episode 62904 ("Put the apple plush toy in the green bowl") was re-checked against the full video after round 1 and stays a success: the judge's 6 frames missed the end of the episode.

## Round 2: 40 targeted labels (15 Dec 2026)

Round 2 held 40 more episodes, chosen with probabilities that favour where the judge has been wrong (16 of the 40 were judge failures). The engine combines the rounds as phases, each with its own inclusion probabilities, so the estimate stays unbiased even though round 2 oversampled likely failures.

| | Judge passed | Judge failed | Total |
| --- | --- | --- | --- |
| Round 2, human: success | 22 | 10 | 32 |
| Round 2, human: failure | 2 | 6 | 8 |
| Both rounds, human: success | 151 | 23 | 174 |
| Both rounds, human: failure | 4 | 12 | 16 |

```text
Success: 93.6%  (95% CI 89% to 96%)  corrected
  labels only: 93.4% (89% to 96%)
  400 episodes, 190 labels (active); effective n 202; judge worth 11 labels
  judge raw: 88.0%
```

The 8 failures found in round 2:

| Episode | Instruction | Failure type | Judge |
| --- | --- | --- | --- |
| 42237 | Press a button on the microwave | approach miss | passed (0.90) |
| 68443 | Throw the yellow packet in the bin | placement miss | passed (0.68) |
| 49382 | Pour the contents of the cup into the bowl | incomplete | failed |
| 6444 | Turn off the fourth adapter switch from the right on the extension cable | wrong object | failed |
| 6479 | Remove a white and orange pen from the far right drawer compartment and place it on top of the oven | wrong object | failed |
| 6659 | Open the drawer and put a lid on the drawer | placement miss | failed |
| 68290 | Pick up the bottles from the counter and put them in the box | incomplete | failed |
| 82989 | Close the wooden box | approach miss | failed |

The estimate moved from 94.8% to 93.6% because round 2 found failures at the rate the judge predicted for its failed episodes; the interval stayed about 7 points wide because the extra failures add variance. Narrowing it to about 4 points would take labelling most of the 400, or a larger sample. For the headline, 6% (4% to 11%) is enough.

Across both rounds, the judge's confident passes are rarely wrong: 4 of 155 judge passes were real failures (2.6%), against 12 of 35 judge failures (34%). Two of those 4 were button presses and a throw, where the frames show the arm near the target but not the result.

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
# after round 1 is labelled
grader-engine --ws runs/droid-audit propose-labels --policy droid-teleop \
  --judge claude-sonnet-f6-observation.images.exterior_1_left+observation.images.wrist_left-grid --budget 40 --seed 1
```

`runs/` and `.data/` are not committed.
