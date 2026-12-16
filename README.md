# grader-engine

grader-engine tells you how often a robot policy or AI agent really succeeds, with an honest confidence interval, when the only scalable judge you have (a VLM, an LLM, a reward model) is sometimes wrong. It then tells you where the policy fails and what to do next: which episodes to label, which judge to stop trusting, which conditions to collect data in, and whether a new checkpoint is safe to ship.

It runs locally, keeps everything in one SQLite workspace, and needs no API keys: the built-in Claude judge runs through headless Claude Code on your own plan.

## What it does

| Layer | Question it answers | Commands |
| --- | --- | --- |
| Measurement | What is the success rate, corrected for judge error, and how sure are we? | `estimate`, `compare`, `audit`, `drift` |
| Analysis | Where and when does the policy fail? | `analyze` |
| Improvement | What should we label, fix or collect next, and can this checkpoint ship? | `propose-labels`, `recommend`, `suite`, `gate`, `report` |

The core idea: a judge's raw pass rate is biased by its mistakes, and human labels alone are too few to be precise. The engine combines both with prediction-powered inference, so a small set of human labels removes the judge's bias while the judge's verdicts on every episode shrink the interval. Labels are chosen by active sampling (episodes the judge is unsure about are labelled first) with the inclusion probabilities recorded, so the estimate stays unbiased. See `docs/design.md` for the method and `docs/system-design.md` for how the pieces fit.

## Install

```bash
pip install "grader-engine[video,hub]"
```

From a clone, for development:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[video,hub]"   # add ,dev for tests
```

`video` (PyAV and Pillow) is needed to show frames to a vision judge. `hub` downloads LeRobot datasets from the Hugging Face Hub.

## Try it in two minutes on simulated rollouts

The simulator creates two checkpoints with known true success rates, two imperfect judges with different blind spots, and hides the ground truth so you can play the human labeller.

```bash
grader-engine --ws demo simulate --n 150
grader-engine --ws demo estimate --policy ckpt-a            # judge-only, uncorrected
grader-engine --ws demo propose-labels --policy ckpt-a --budget 30 --out round1.csv
grader-engine --ws demo simulate-label round1.csv           # stands in for a human
grader-engine --ws demo import-labels round1.csv --labeller kevin
grader-engine --ws demo estimate --policy ckpt-a            # corrected, with a 95% CI
grader-engine --ws demo audit --policy ckpt-a               # which judge misses what
grader-engine --ws demo recommend --policy ckpt-a
grader-engine --ws demo propose-labels --policy ckpt-b --budget 30 --out round1b.csv
grader-engine --ws demo simulate-label round1b.csv
grader-engine --ws demo import-labels round1b.csv --labeller kevin
grader-engine --ws demo suite --policy ckpt-a
grader-engine --ws demo gate --baseline ckpt-a --candidate ckpt-b   # exit 0 pass, 1 fail, 2 inconclusive
grader-engine --ws demo report --policy ckpt-b --baseline ckpt-a --out report.html
```

## Use it on real robot rollouts

```bash
grader-engine --ws .grader init
grader-engine --ws .grader import-lerobot your-org/your-eval-rollouts --policy ckpt-1200 --attributes conditions.json
grader-engine --ws .grader judge --claude --model sonnet --frames 8      # Claude Code on your plan
grader-engine --ws .grader null-test --transforms truncate,static       # episodes that must fail
grader-engine --ws .grader judge --claude --kind null
grader-engine --ws .grader propose-labels --budget 25
grader-engine --ws .grader label --labeller kevin                        # browser page: S success, F failure
grader-engine --ws .grader report --out report.html
```

`label` opens a local page that plays each episode's clips and saves a label per keypress; the CSV sheet that `propose-labels` writes still works with `import-labels`. `label --disputed` queues only the labelled episodes some judge disagrees with, which is where a dataset's own labels are most likely wrong. A dataset recorded as all successes or all failures can be labelled on import with `--outcome success` or `--outcome failure`; `--task` replaces a task string that gives the outcome away, and `--attr setup=lab-a` adds a condition to every episode. To audit a dataset's own success labels instead of trusting them, import with `--audit-labels`: the claimed outcome is kept as the attribute `dataset_outcome` (hidden from labellers) and only human labels count as truth.

For large runs, `judge --claude --grid` shows Claude each camera's frames as one tiled image, which takes about half the time per call.

`conditions.json` maps episode index to the conditions you varied, for example `{"0": {"object": "cube", "position": "far"}}`. Slicing finds which of them hurt. Any other judge works through `--command "<cmd>" --name <name>`: the engine sends the prompt on stdin and reads a JSON verdict (`{"passed": bool, "score": 0..1, "failure_type": "...", "rationale": "..."}`) from stdout.

AI agents and RL environments use `import-jsonl` with one episode per line (`id`, `task`, `policy`, optional `attributes`, `artifacts.transcript`, inline `verdicts` and `labels`), then the same commands with `judge --claude --agent`.

## First run on a real dataset (7 Dec 2026)

`lerobot/svla_so101_pickplace`: 50 teleoperated SO-101 episodes of putting a pink Lego brick into a transparent box, all successful. Claude Sonnet judged them through Claude Code on the Max plan, with 6 frames from each of two cameras.

| Episodes | Judged | Claude's verdict | Correct |
| --- | --- | --- | --- |
| Real, first 15 | 15 | 15 pass | 15 of 15 |
| Truncated at 30% of the episode (null) | 10 | 10 fail | 10 of 10 |
| First frame repeated (null) | 10 | 10 fail | 10 of 10 |

A call took about 9 seconds; Claude Code reported an API-equivalent cost of about $0.20 each, which the Max plan covers. This proves the pipeline end to end (import, exclusive-end frame extraction, the headless judge, null tests, audit), not the judge's accuracy: teleoperated demonstrations contain no real failures, so the false-accept rate is still unknown. Measuring it needs policy rollouts with real failures, which is the next step.

A second, harder benchmark of real failures is written up in `docs/judge-benchmark.md`: on a tea-bag task, Sonnet and Opus pass about three quarters of the episodes recorded as failures while Haiku passes none, and which is right waits on human labels.

## Development

```bash
.venv/Scripts/python scripts/check.py       # everything CI checks: Black, Ruff, mypy and the tests
.venv/Scripts/python -m pytest -m real_data # only the tests on the downloaded SO-101 dataset (they also run in the full suite when it is present)
git config core.hooksPath .githooks         # once per clone: run check.py before every push
```

CI runs `scripts/check.py` on Linux and Windows on every push, then builds the package and runs the installed wheel. A release publishes only after the same CI passes on the tagged commit. To release, bump `version` in `pyproject.toml` and push a matching tag (`git tag v0.1.0 && git push origin v0.1.0`); `.github/workflows/release.yml` publishes to PyPI by trusted publishing, once a pending publisher for this repository is set up on pypi.org.

Docs: `docs/design.md` (what and why), `docs/architecture.md` (components and dependencies), `docs/system-design.md` (schema, algorithms, workflows, failure modes), `docs/judge-benchmark.md` (Claude judges on real SO-101 failures).
