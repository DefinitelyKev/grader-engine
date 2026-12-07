# Claude as a VLM judge on real SO-101 failures (7 Dec 2026)

## Summary

Three Claude models judged 90 real SO-101 episodes (53 successes and 37 failures, by dataset provenance) from 6 frames per camera. On one setup all three are right about failures. On the other, Sonnet and Opus pass about three quarters of the episodes recorded as failures, while Haiku passes none but rejects a quarter of the successes.

The disagreement cannot be settled yet. Either the larger models share a blind spot, or the dataset's "failed" set contains episodes that ended in success. The next step is a person labelling the 31 disputed episodes with `label --disputed`; hand labels outrank dataset labels, so every number below updates from that.

## The benchmark

| Setup | Dataset | Episodes | Cameras | Task shown to the judge |
| --- | --- | --- | --- | --- |
| bowl | `a23v/failure_recognition_success` and `_failure` | 30 successes, 15 failures | 1 webcam, 10 fps | Pick up object and place in bowl |
| teabag | `eruedas/so101_3cams_pickplace-tea-bag_real_v4.0` (every 4th) and `so101_3cams_failed-pickplace-tea-bag_real_v4.0` | 28 successes, 22 failures | gripper, left, top; 30 fps | Grab the tea bag and place it in the mug. |

The outcome of each episode is the set it was recorded into. The bowl failure set's own task text ends in "failure examples", so every bowl episode was judged against the success set's task. All episodes are teleoperated, so the failures are failed human attempts, not policy failures.

Each judge ran headless through Claude Code on a Max plan with the engine's robot prompt, 6 evenly spaced frames per camera from the episode's first to last frame, and a JSON schema for the reply. The workspace is `runs/so101-judge-bench` (not committed).

## Results against the dataset's labels

| Judge | Failures passed (false accept) | Successes failed (false reject) | Accuracy | Median seconds per call | API-equivalent cost per call |
| --- | --- | --- | --- | --- | --- |
| Haiku | 0 of 37 (0%, CI 0% to 9%) | 11 of 53 (21%) | 88% | 18.7 | $0.10 |
| Sonnet | 17 of 37 (46%, CI 31% to 62%) | 6 of 53 (11%) | 74% | 17.7 | $0.43 |
| Opus | 16 of 37 (43%, CI 29% to 59%) | 4 of 53 (8%) | 78% | 22.2 | $0.80 |

By setup:

| Judge | bowl: failures passed | bowl: successes failed | teabag: failures passed | teabag: successes failed |
| --- | --- | --- | --- | --- |
| Haiku | 0 of 15 | 4 of 25 | 0 of 22 | 7 of 28 |
| Sonnet | 0 of 15 | 5 of 25 | 17 of 22 | 1 of 28 |
| Opus | 0 of 15 | 4 of 25 | 16 of 22 | 0 of 28 |

The cost column is what Claude Code reports the call would cost on the API; on the Max plan it is covered by the subscription.

## What the judges' reasons show

- **Sonnet and Opus infer success from absence.** On the disputed tea-bag episodes their reasons read "the bag is gone from the gripper after passing over the mug and not visible on the table, so it is most likely inside the mug", with scores around 0.7. They do not claim to see the bag in the mug.
- **Haiku demands visible proof.** It fails episodes where it cannot see the bag in the mug at the end, including 7 from the success set. On 4 of those it says the bag is back on the table in the final top-camera frame, which, if true, means the success set holds failures too.
- **Bowl episodes involve a human hand.** Haiku's rejected bowl successes mention a person moving the object and no visible bowl, which suggests the bowl set's "successes" are not all clean robot completions.

## What this does and does not establish

- It establishes that model choice changes the measured success rate a lot on the same videos: on the tea-bag task, Haiku and Opus disagree on 16 of 22 recorded failures.
- It does not establish which judge is right. The labels are provenance, not human judgement, and the judges' own reasons point at likely label errors in both directions.
- Six frames per camera at 512 pixels may be too few to see a small tea bag inside a mug. A judge version with more frames near the end is the obvious next variant, compared on the same episodes with `drift`.

## Next steps

1. A person labels the disputed episodes: `grader-engine --ws runs/so101-judge-bench label --disputed --labeller kevin` (31 episodes: 18 tea-bag failures, 8 tea-bag successes, 5 bowl successes).
2. Re-run `audit` and this table on the corrected labels.
3. If the larger models are wrong, test a prompt that requires seeing the object in the target and more frames from the end of the episode, as a new judge version.
4. Repeat on policy rollouts with real failures, which is the case this engine is for.
