# Gotchas

Non-obvious traps in grader-engine. Search here before debugging anything odd.

## Data and video

### LeRobot `to_timestamp` is exclusive: the frame at it belongs to the next episode (6 Dec 2026)
- **See:** the last extracted frame of a successful SO-101 episode shows the brick back on the table, so a vision judge would call every success a failure.
- **Cause:** LeRobot v3 packs many episodes into one video file, and an episode spans `[from_timestamp, to_timestamp)`. Sampling at `to_s - 0.001` picks the next frame (`to_s`), which is the next episode's first frame after the scene reset. Seen on `lerobot/svla_so101_pickplace` episode 3: 32.733 s is the reset, 32.700 s is the brick in the box.
- **Fix:** `judges/frames.py` `extract_frames` stops at `end - 1/fps`, using the stream's frame rate. Keep any new video code on the same rule.

### Public "failure" datasets: check the task text and whether failures have one (7 Dec 2026)
- **See:** `a23v/failure_recognition_failure` has the task "Pick up object and place in bowl - failure examples", which hands the judge the answer. In `lerobot/droid_1.0.1`, 172 of the 173 failed episodes (reward 0 at the end) in the first data file have an empty `language_instruction`, so there is no task to judge them against.
- **Cause:** failure sets are recorded for training failure detectors, not for blind judging, and DROID only crowd-annotated instructions for successes.
- **Fix:** import with `--outcome failure --task "<the success set's task>"`. Skip DROID failures for judge benchmarks. Outcome by provenance is still an assumption: have a person label a sample with `label`, since a hand label outranks the dataset's.

### DROID packs each camera into its own video files (14 Dec 2026)
- **See:** a sampler that required both cameras of an episode to share one file number found 0 eligible episodes in 8 files.
- **Cause:** in `lerobot/droid_1.0.1` every camera has its own file sequence: episode 30000 is in wrist file 56, exterior_1 file 94 and exterior_2 file 93. Only 420 of 95,658 episodes share a number by chance.
- **Fix:** `scripts/droid_audit_prepare.py` samples by the first camera's files, then downloads whichever file holds each sampled episode for every other camera (20 files for 400 episodes across 8 exterior files).

## Judges

### A headless Claude judge loads every MCP server unless told not to (14 Dec 2026)
- **See:** a Sonnet judge call on 12 small frames reported about $1.00 notional cost per episode, which drains the Max plan fast.
- **Cause:** `claude -p` starts all of the user's MCP servers and sends their tool lists with each call. Adding `--strict-mcp-config` cut the same call to $0.11 (DROID episode 41990). Tiling each camera's frames into one image (`--grid`) brought it to $0.10 and cut latency from 11 s to 6 s, because the judge makes 2 Read calls instead of 12.
- **Fix:** `judges/command.py` `claude_judge` passes `--strict-mcp-config` and `--disable-slash-commands`. Use `--grid` for large runs. Don't use `--bare`: it reads only `ANTHROPIC_API_KEY`, which would move the judge onto API billing.

## Statistics

### Several labelling rounds must be combined as phases, not pooled or replaced (7 Dec 2026)
- **See:** pooling every label with its own round's weight made 60 labels give a wider interval than 30 (weights summed to about 1.5 times the episode count). Scoring only the newest round, with earlier labels as known values, wasted them: ±10% at 120 labels against ±7.4% now.
- **Cause:** each round samples only from what is still unlabelled, so each round is its own unbiased estimate of the total over the episodes it covers. Pooling counts the population once per round; keeping only the last round throws the others' information away.
- **Fix:** `stats/estimators.py` `Design` holds one `Phase` per round (labels from before the round are known, `pi = 1`) and averages the phases per coverage stratum with weights fixed by the design, `1 / sum((1 - pi) / pi)` over candidates. `measure/data.py` `_design` builds it. Never choose the phase weights from the labels, or the average stops being unbiased.

### Choosing the judge signal by smallest estimated variance breaks coverage (7 Dec 2026)
- **See:** with three candidate signals (raw judges, calibrated judges, calibrated judges plus conditions), picking the one with the smallest estimated variance gave 93% coverage over 400 simulations, against 95% for any fixed choice, at the same width.
- **Cause:** the variance estimates are noisy, so the minimum is biased low: the pick favours whichever signal happened to look best on these labels.
- **Fix:** `measure/predict.py` `build_predictor` always uses the fullest calibrated model it can fit, else the best raw judge. `improve/judges.py` still reports what every signal is worth.

### Do not fit the judge weight (lambda) inside a slice (6 Dec 2026)
- **See:** the cylinder slice read 4% success when the truth was 24%.
- **Cause:** a slice holds few randomly sampled labels. When those are all failures the estimated variance at lambda 0 is near zero, so variance-minimising lambda dropped the judge.
- **Fix:** `analyze/slices.py` fits lambda once on the whole scope (`scope_lambda`) and reuses it in every slice and gate check.

## Tooling

### Running Python from inside `src/grader_engine` breaks the standard library
- **See:** `python -c "import av, PIL"` segfaults (exit 139) when the working directory is `src/grader_engine`.
- **Cause:** `python -c` puts the working directory on `sys.path`, and `grader_engine/types.py` shadows the standard `types` module.
- **Fix:** run Python from the repo root (or with `-I`).

### Local Python 3.13 accepts syntax that breaks the supported 3.11 (7 Dec 2026)
- **See:** CI on Python 3.11 failed collection with `SyntaxError: f-string: unmatched '('` at `f"/video?ep={quote(eid, safe="")}..."`, while every local check passed.
- **Cause:** reusing the outer quote inside an f-string expression is legal only from Python 3.12 (PEP 701). The venv runs 3.13, and mypy's `python_version = "3.11"` does not re-parse with the older grammar.
- **Fix:** CI's 3.11 job catches it. To check locally: `py -3.11 -c "import ast,sys; [ast.parse(open(f,encoding='utf-8').read(), f) for f in sys.argv[1:]]" $(git ls-files 'src/*.py' 'tests/*.py')`.
