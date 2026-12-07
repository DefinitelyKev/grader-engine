# Grader engine: architecture

The engine is a pipeline over one data model. Adapters turn each system's logs into **graded episodes**; judges add verdicts; humans add a few labels; three layers (measure, analyze, improve) read the workspace and write reports. Nothing in the core knows whether an episode came from a robot or an agent.

## Components

```mermaid
flowchart TB
    subgraph Inputs
        LR[LeRobot dataset<br/>v2.1 or v3.0]
        JL[JSONL episodes<br/>agents, RL environments]
        SH[Labelling sheet CSV]
    end
    subgraph Adapters
        LRA[adapters.lerobot]
        JLA[adapters.jsonl]
    end
    subgraph Judges
        CMD[judges.command<br/>any CLI, e.g. claude -p]
        FR[judges.frames<br/>video to JPEG frames]
        NULL[judges.null<br/>truncate, static, task swap]
    end
    WS[(Workspace<br/>SQLite + trajectories)]
    subgraph Measure
        EST[estimate<br/>corrected success rate]
        AUD[audit<br/>judge error, dark current, drift]
        CMP[compare<br/>checkpoint differences]
    end
    subgraph Analyze
        SL[slices]
        CL[clusters]
        LOC[localize]
    end
    subgraph Improve
        ACT[active labelling]
        CAL[judge value]
        REC[recommendations]
        GATE[regression suite and gate]
    end
    REP[Reports<br/>Markdown, HTML, JSON]

    LR --> LRA --> WS
    JL --> JLA --> WS
    WS --> FR --> CMD --> WS
    WS --> NULL --> WS
    SH --> WS
    WS --> Measure
    WS --> Analyze
    Measure --> Improve
    Analyze --> Improve
    ACT --> SH
    Measure --> REP
    Analyze --> REP
    Improve --> REP
```

## Layers and what each owns

| Package | Owns | Depends on |
| --- | --- | --- |
| `grader_engine.types` | Dataclasses: `Episode`, `Verdict`, `Label`, `Estimate` | nothing |
| `grader_engine.store` | The workspace: schema, imports, queries, trajectories | `types` |
| `grader_engine.stats` | Pure numerics: intervals, the rectified estimator, hypothesis tests, logistic regression, k-means | numpy, scipy |
| `grader_engine.measure` | Assembling a scope's arrays and sampling design; the cross-fitted judge signal; estimates, audits, comparisons, drift, human agreement, null tests | `store`, `stats` |
| `grader_engine.analyze` | Slices, clusters, onset localisation | `measure`, `stats` |
| `grader_engine.improve` | Active labelling, judge value, recommendations, regression suite and gate | `measure`, `analyze` |
| `grader_engine.adapters` | LeRobot and JSONL import | `store` |
| `grader_engine.judges` | Judge protocol, command judges, frame extraction, null transforms | `store` |
| `grader_engine.report` | Markdown, HTML and JSON reports | all of the above |
| `grader_engine.cli` | The `grader-engine` command | all of the above |
| `grader_engine.sim` | Simulated workspaces with known truth, for tests and demos | `store` |

Dependencies point one way: `stats` never imports from the engine, `measure` never imports `analyze` or `improve`. The statistics can be tested without a workspace, and a hosted service can reuse everything below `cli`.

## The improvement loop

```mermaid
flowchart LR
    R[Run rollouts] --> J[Judges score every episode]
    J --> P[Engine proposes labels<br/>where the judge is least certain]
    P --> H[Human labels 20 to 50]
    H --> E[Corrected estimate<br/>and judge audit]
    E --> A[Failure analysis:<br/>slices, clusters, onset]
    A --> D[Recommendations:<br/>collect, harvest, fix judge]
    D --> T[Train next checkpoint]
    T --> G{Gate against baseline}
    G -->|pass| R
    G -->|inconclusive| P
    G -->|fail| A
```

Two things improve on each turn. The **measurement** improves: each labelling round goes where it narrows the interval most, every round adds to the estimate rather than replacing the last, and the calibration model of judges and conditions is refitted on more labels, so the same budget buys a tighter answer. The **policy** improves: recommendations point data collection at the slices that cost the most success, and the regression suite pins every fixed failure so it cannot come back unnoticed.

## Extension points

| To add | Implement | Example |
| --- | --- | --- |
| A new system | An adapter that writes `Episode` rows (and optional trajectories, attributes, numeric features) | Inspect AI eval logs, Isaac Lab rollouts |
| A new judge | A command template that reads a prompt on stdin and prints JSON `{passed, score, failure_type, rationale}`; or verdicts imported from JSONL | GPT or Gemini VLM judges, a programmatic checker |
| A new null test | A transform that derives an episode whose correct verdict is known | Reversed video, wrong camera |
| A new failure taxonomy | `Workspace.set_taxonomy`, stored in the workspace | Agent taxonomy: wrong tool, gave up, hallucinated success |

## Robots and agents through one core

| Concept | Robot (LeRobot) | Agent or RL environment (JSONL) |
| --- | --- | --- |
| Episode | One rollout of a policy on a task | One run of an agent on a task |
| Policy | A checkpoint (ACT, Diffusion Policy, SmolVLA, π0) | Model plus prompt plus tools |
| Judge | VLM on video frames, success detector | LLM judge, rubric grader, verifier |
| Trajectory | Joint states over time (`observation.state`) | Optional per-step numeric features |
| Attributes | Start position, object, lighting | Task family, difficulty, tool set |
| Null test | Truncated or static video, swapped task | Empty answer, swapped task |

## Deployment shape

v0 is a pip-installable library with a CLI and a local workspace. The hosted service (see `system-design.md`) keeps the same layers: the workspace becomes Postgres plus object storage, the CLI becomes an API, and judges run as queued jobs. The statistics and analysis code move unchanged.
