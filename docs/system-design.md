# Grader engine: system design

How the v0 engine stores data, computes its numbers and runs its workflows, what goes wrong and how it is handled, and how the same code becomes a hosted service. The reasons behind the statistical choices are in `design.md`; the package layout is in `architecture.md`.

## A workspace is one folder: a SQLite file plus per-episode arrays

`grader-engine --ws <folder> init` creates:

| Path | Holds |
| --- | --- |
| `engine.db` | Episodes, verdicts, labels, labelling rounds and their inclusion probabilities, metadata |
| `trajectories/<episode>.npz` | Joint states over time (`states`, `fps`) for robot episodes |
| `frames/<episode>/` | JPEG frames extracted for vision judges, with a JSON index per camera and frame count, so re-judging never decodes video twice |
| `truth.json` | Only in simulated workspaces: the hidden truth the simulator labels from |

### Tables

```mermaid
erDiagram
    episodes ||--o{ verdicts : "judged by"
    episodes ||--o{ labels : "labelled by"
    episodes ||--o{ inclusion : "candidate in"
    rounds ||--o{ inclusion : "offered"
    episodes ||--o{ episodes : "null episode of"
    episodes {
        text id PK
        text task
        text policy
        text system "robot or agent"
        text kind "rollout or null:<transform>"
        text parent_id
        json attributes "conditions: object, lighting"
        json features "numeric summaries"
        json artifacts "videos, trajectory, transcript"
    }
    verdicts {
        text episode_id PK
        text judge PK
        text version PK
        int passed
        real score "probability of success"
        text failure_type
        text rationale
        real cost_usd
        real latency_s
    }
    labels {
        text episode_id PK
        text labeller PK
        int passed
        text failure_type
        int failure_step
        int adjudicated
    }
    rounds {
        int id PK
        json scope
        int budget
        text method
    }
    inclusion {
        int round_id PK
        text episode_id PK
        real pi
        int selected
    }
```

- **One gold label per episode.** When labellers disagree, an adjudicated label wins; otherwise the majority, and a tie goes to the earliest label. `gold_labels()` resolves this once, and the agreement between labellers is reported separately.
- **A judge is `name@version`.** Changing a prompt or model is a new version, so old verdicts stay comparable and `drift` can compare versions on the same episodes.
- **Imports are idempotent.** Episode ids are stable (`<dataset>/ep0007`), and every write is an upsert, so re-importing a dataset or re-running a judge updates rows rather than duplicating them.
- **`meta` holds small settings as JSON:** the regression suite, and the failure types judges and labellers choose from. The robot defaults are `approach_miss`, `grasp_miss`, `grasp_slip`, `placement_miss`, `collision`, `stall`, `wrong_object`, `incomplete` and `other`; `Workspace.set_taxonomy` replaces them, for example with an agent taxonomy.

## Every number comes from one estimator over a sampling design

### The data a scope reduces to

`measure.data.load_scope` turns a scope (policy, optional task, episode kind) into arrays over its N episodes: judge probabilities (N × judges), gold labels where present, episode conditions, and the **sampling design**. Every analysis takes a `ScopeData` and nothing else, so slices, gates and audits run the same code on subsets.

### The design records how each label came to exist

```mermaid
flowchart TB
    R1[Round 1<br/>candidates: all unlabelled<br/>pi recorded for each] --> L1[Labels come back]
    L1 --> R2[Round 2<br/>candidates: still unlabelled<br/>earlier labels known, pi = 1]
    R2 --> L2[Labels come back]
    H[Labels nobody asked for] --> U[Uniform pseudo-round<br/>over episodes no round covered]
    L1 --> D[Design: one phase per round]
    L2 --> D
    U --> D
```

`_design` in `measure/data.py` builds one `Phase` per labelling round:

- **Domain:** the round's candidates plus episodes labelled before the round (known to it).
- **Inclusion probability:** the recorded `pi`, scaled by the round's response rate when a sheet comes back incomplete (missing at random within the round, reported as a warning).
- **Selected:** known episodes, and candidates chosen and then labelled.

Labels that no round asked for form one uniform pseudo-phase over the episodes no round covers, reported as "assumed to be a random sample". The design kind (`active`, `mixed`, `uniform`, `none`) is printed with every estimate.

### The estimate

For a judge signal `h` (see below) and weight `λ`:

1. **Within each phase,** the total of `Y` over the phase's domain is estimated as `Σ λh + Σ_selected (Y − λh − c)/π` plus `c` times the domain size, where `c` is the Hájek mean residual. Its variance is the Horvitz-Thompson form `Σ_selected (1 − π) (Y − λh − c)² / π²`.
2. **Across phases,** episodes are grouped into strata by which phases cover them. In each stratum the phase totals are averaged with weights `q_k ∝ 1 / Σ_candidates (1 − π)/π`. A phase that knows every episode in the stratum gets all the weight.
3. **The estimate** is the sum over strata divided by N. Its variance is `Σ q_k² V_k` per stratum, plus the superpopulation term `θ̃(1 − θ̃)/N` for the rollouts themselves, plus one pseudo-observation of 0.25 blended into the sampled labels so the variance never collapses to zero with few labels.
4. **λ** is chosen from a grid of 21 values in [0, 1] to minimise the variance, once per scope.
5. **The interval** is a Wilson interval at `n_eff = θ̃(1 − θ̃)/V`, with the Korn-Graubard adjustment (t quantile at labels − 1 degrees of freedom).

`stats.rectified_mean(h, y, design)` returns the estimate, interval, `n_eff`, λ and any warning. `labels_only(y, design)` is the same with `h = 0`, so "what the judge is worth" is `n_eff(judge) − n_eff(labels only)`.

### The judge signal

`measure/predict.py` builds `h` in a fixed order of preference:

1. A logistic model on every judge's log-odds plus episode conditions: one-hot columns for categorical conditions with 2 to 6 values, standardised numeric conditions with more than 6 values, each present in at least 80% of episodes.
2. The same model without conditions, when no condition qualifies.
3. The raw judge that agrees most with the labels, when there are fewer than 12 labels or fewer than three of either outcome.

The model is cross-fitted in 5 folds, weighted by each label's design weight: a labelled episode is predicted by a model that never saw it, and unlabelled episodes get the mean of the fold models. A missing verdict is filled with that judge's mean before fitting.

### Active labelling

`improve/active.py` `propose_labels`:

1. **Candidates** are every unlabelled episode in scope.
2. **Uncertainty** `u = sqrt(h(1 − h))` from the calibrated model when it can be fitted, else from each verdict's estimated error rate, raised to the judges' disagreement (the minority share of verdicts) where that is larger.
3. **Probabilities** are `π = budget × (0.3 / n + 0.7 × u / Σu)`, capped at 1 with the excess redistributed until no probability exceeds 1.
4. **Selection** is systematic sampling over a random order, which gives exactly `budget` episodes.
5. **Recording:** a `rounds` row and an `inclusion` row for every candidate, selected or not, then a CSV sheet with columns `episode_id, policy, task, video, attributes, outcome, failure_type, failure_step, notes`.

Labels come back one of two ways:

- **The labelling page (`label`)** serves the latest round's chosen episodes, every episode of a policy with `--policy`, or with `--disputed` the labelled episodes where some judge's verdict contradicts the label, most contradicted first, on `127.0.0.1` only. For each episode it shows the task, its conditions, each camera's clip looping between the episode's start and end, and 12 frames per camera. S saves a success, F a failure, a number key picks the failure type, and clicking a frame records where the failure began (as a step at the dataset's frame rate). Each label is written to the workspace as it is made. The page never shows judge verdicts or other people's labels, and the server serves only the queued episodes' own videos and frames, so a crafted URL cannot read other files.
- **The CSV sheet (`import-labels`)** is read back skipping blank outcomes and rejecting an outcome that is not success or failure (`yes`, `pass`, `1` and similar are accepted) or a failure type outside the taxonomy, naming the row number.

Both write the same `labels` rows, so the design treats them identically.

### Analysis

| Step | Algorithm | Guard against false findings |
| --- | --- | --- |
| Slices | Each categorical condition value, and numeric conditions split at quartiles; the estimator inside the slice with the scope's λ; a two-sided z test of slice against complement | Benjamini-Hochberg at 10% FDR, with a condition and its complement counted as one test; slices with no labels are never significant |
| Onset | Success envelope per task: successful trajectories resampled to 100 progress points, per-joint mean and spread. Onset is the first of 5 consecutive points with any joint more than 3 spreads out | Needs at least 5 successful trajectories of the task; otherwise says so and reports none |
| Signature | Per joint, the mean signed z-score from onset to end | Only for failures with an onset |
| Clusters | k-means (k from 2 to 6) on signatures plus onset, or on summary features and conditions without trajectories | Every group at least 5% of failures and at least 3; silhouette at least 0.15, else one group |
| Group description | Conditions with lift at least 1.5 and share at least 50% in the group | Shown only when there is more than one group |

### Improvement

- **`recommend`** ranks recommendations by expected gain in overall success. Measurement comes first while the interval is wider than the target (±5% by default): "label the first batch" or "label N more". Then judge fixes (do not use a judge whose value is negative; a miss rate of at least 30% on a failure type with 3 or more cases; dark current above 10%). Then data: collect in a significant weak slice, ranked by share × gap, and harvest successful rollouts from that slice as demonstrations. Then failure groups to investigate. A group where 60% or more of the traced members never leave the success envelope is flagged as likely judge false rejects, to label first.
- **`suite`** pins the overall rate and every significant weak slice as checks. Each check stores the baseline's estimate and the number of rollouts needed to catch a fall of 15 points. It is stored in `meta`.
- **`gate`** compares a candidate with the baseline overall and in every pinned slice and returns: **fail** (exit 1) if the overall rate or any pinned slice dropped significantly; **pass** (exit 0) if not, and the interval on the overall difference rules out a drop of more than the tolerance (5 points); otherwise **inconclusive** (exit 2), with roughly how many times the data would settle it. It also says when a slice has fewer candidate rollouts than its check needs.

## Workflows

### Measure a checkpoint

```mermaid
sequenceDiagram
    actor E as Engineer
    participant CLI as grader-engine
    participant WS as Workspace
    participant J as Judge command
    E->>CLI: import-lerobot org/dataset --policy ckpt-12
    CLI->>WS: episodes, trajectories, video spans
    E->>CLI: null-test --policy ckpt-12
    CLI->>WS: null episodes, labelled failure by construction
    E->>CLI: judge --claude --policy ckpt-12
    loop each episode, in parallel
        CLI->>WS: read episode, extract frames (main thread)
        CLI->>J: prompt on stdin, frame paths
        J-->>CLI: JSON verdict on stdout
        CLI->>WS: store verdict at once
    end
    E->>CLI: propose-labels --budget 30
    CLI->>WS: round, pi for every candidate
    E->>CLI: label --labeller kevin
    CLI-->>E: labelling page on 127.0.0.1
    E->>WS: one label per keypress
    E->>CLI: estimate / audit / report
    CLI-->>E: corrected rate with interval, judge audit, next steps
```

Repeat `propose-labels` and `label` until `recommend` stops asking for labels.

### Gate a new checkpoint in CI

```mermaid
sequenceDiagram
    participant CI
    participant CLI as grader-engine
    participant WS as Workspace
    CI->>CLI: import-lerobot new rollouts --policy ckpt-13
    CI->>CLI: judge --policy ckpt-13
    CI->>CLI: gate --baseline ckpt-12 --candidate ckpt-13
    CLI->>WS: suite, verdicts, labels for both
    alt exit 0
        CLI-->>CI: pass
    else exit 1
        CLI-->>CI: fail, with the slice that regressed
    else exit 2
        CLI-->>CI: inconclusive, label N more
    end
```

An inconclusive gate is not a pass. CI should block or ask for a labelling round, depending on the team's tolerance.

## Failure modes and how each is handled

| Failure | Handling |
| --- | --- |
| A judge call fails, times out or returns bad JSON | Recorded as an error for that episode; the run continues; re-running judges only what is missing |
| A judge returns a score outside [0, 1] or a non-boolean `passed` | Rejected by `parse_verdict`, recorded as an error |
| Claude Code returns `is_error` (rate limit, auth) | Rejected with its message, recorded as an error |
| A video is missing or unreadable | That episode is skipped with the error before any call is made |
| A labelling sheet comes back incomplete | Missing labels treated as missing at random within the round; warning printed |
| Someone labels episodes nobody asked for | Treated as a uniform sample of uncovered episodes; warning printed |
| Too few labels to calibrate | Falls back to the best raw judge |
| No labels at all | The judge's raw rate is reported with a warning that it is not a corrected estimate |
| Malformed JSONL or CSV input | Rejected with the line or row number and the field |
| Workspace folder missing | Exit 2 with the `init` command to run |

## Judge commands run with the user's rights: treat them as code

- **No shell.** A command judge is split with `shlex` and run as an argument list, so episode text cannot inject shell syntax. The prompt goes on stdin.
- **Episode text is untrusted.** Task strings and transcripts come from datasets and agent logs. They go into the judge's prompt, never into a command line or a file path. Episode ids are sanitised before becoming folder names.
- **The Claude judge can read files and nothing else.** It runs `claude -p` with `--tools Read`, `--permission-mode dontAsk`, a JSON schema for the reply, no session persistence, and the frames folder as its working directory. The agent judge gets no tools at all.
- **Billing stays on the Max plan.** `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are removed from the judge's environment, so a key left in the shell cannot switch it to pay-per-use billing.
- **Reports escape all text.** HTML reports escape episode text, rationales and notes before rendering.

## Testing

`pytest` runs 92 tests in about a minute. CI (`.github/workflows/ci.yml`) runs `scripts/check.py` (Black, Ruff, mypy and the tests) on Linux (Python 3.11 and 3.13) and Windows (3.13), then builds the package, checks it with `twine` and runs the installed wheel.

| File | Covers |
| --- | --- |
| `test_stats.py` | Intervals, the estimator on known cases, phase combination, λ selection, Korn-Graubard |
| `test_store.py` | Schema, upserts, gold-label resolution, trajectories |
| `test_measure.py` | Coverage and bias against simulated truth, multi-round designs, nonresponse, calibration, audits, compare, drift, null tests |
| `test_analyze_improve.py` | Planted slices found, null slices not; clusters recover failure modes; onset within tolerance; recommendations; suite and gate verdicts |
| `test_adapters.py` | Synthetic LeRobot v3.0 and v2.1 datasets, the real SO-101 dataset, JSONL round trip and errors |
| `test_judges.py` | Verdict parsing, command judges (errors, skips, billing keys stripped), frame extraction on a synthetic two-episode video, null transforms, the real SO-101 last frame |
| `test_cli.py` | Every command through `main()`, exit codes, three report formats, HTML escaping |
| `test_labelling.py` | The labelling server: queue, hidden verdicts and other labellers, frames, video byte ranges, saving, rejected input, files outside the queue |

Tests marked `real_data` need `.data/lerobot__svla_so101_pickplace` and are skipped without it. The coverage studies behind `design.md` (400 simulated evaluations each) are too slow for the suite; the suite checks coverage on fewer seeds with a looser bound.

## The hosted version keeps the layers and swaps the storage

```mermaid
flowchart LR
    SDK[Python SDK and CLI] --> API[API service]
    UI[Web app: reports, labelling UI] --> API
    API --> PG[(Postgres<br/>same tables, plus org_id)]
    API --> S3[(Object storage<br/>videos, frames, trajectories)]
    API --> Q[Job queue]
    Q --> W[Judge workers<br/>command judges in sandboxes]
    Q --> A[Analysis workers<br/>stats, measure, analyze, improve unchanged]
    W --> PG
    A --> PG
```

- **Storage:** the SQLite schema moves to Postgres with an `org_id` on every table and row-level security; trajectories and frames move to object storage keyed the same way.
- **Judges** become queued jobs with per-org concurrency and cost limits; command judges run in sandboxes, since customers will supply their own.
- **Labelling** moves from CSV to a web UI that shows frames and video, still hiding verdicts, and writes the same `inclusion` rows.
- **What does not change:** `stats`, `measure`, `analyze` and `improve` take arrays and a design, not a database, so they move unchanged.
