# Grader engine: design doc

Status: v0 built and validated 7 Dec 2026. Owner: Kevin Nguyen.

## Summary

The grader engine tells a team how far to trust an evaluation result, why its policy fails, and what to do next. It takes episodes (robot rollouts, agent transcripts, RL-environment runs), the verdicts that automated judges gave them, and a small number of human labels. From those it produces:

- **A corrected success rate with an honest confidence interval.** It uses every judge verdict for precision and the human labels to remove the judge's bias.
- **An audit of each judge:** false-accept and false-reject rates, per task and per failure type, its "dark current" on inputs that should never pass, and drift between judge versions.
- **Failure analysis:** which conditions (slices) a policy fails in, clusters of similar failures, and the point in a trajectory where a failure starts.
- **An improvement loop:** which episodes a human should label next (active labelling), a calibration model that combines the judges with the conditions each episode ran under, data-collection recommendations ranked by expected gain, and a regression gate that says whether a new checkpoint is better, worse or not yet distinguishable.

It ships as a Python library and a CLI over a local workspace. The robot adapter (LeRobot v2.1 and v3.0 datasets) is the first; a generic JSONL adapter covers agent transcripts and RL-environment logs with the same engine.

## Problem

Teams training robot policies and AI agents now score most episodes with automated judges: a vision-language model (VLM) watching a rollout video, an LLM grading a transcript, or a programmatic verifier in an RL environment. Those judges are wrong in ways nobody measures. Three consequences follow.

1. **Success rates are biased.** A judge that accepts 30% of "grasp slip" failures inflates the success rate of every policy that slips. Two papers in 2026 report the same pattern for LLM judges: consistent scores, systematic bias, and error that changes with the version of the system being judged.
2. **Comparisons are noisy.** Robot evaluation runs 20 to 50 trials per checkpoint. Most "improvements" between checkpoints are inside the noise, and teams do not report intervals.
3. **Failures stay anecdotal.** Teams watch videos and keep notes. Nobody turns failure patterns into data-collection priorities or regression tests.

Human labels fix the bias but are expensive: a careful label of a manipulation video takes one to three minutes. The design problem is to get the most trustworthy measurement per human label.

## Goals

1. Report a policy's success rate with a confidence interval that holds its stated coverage, even when the judge is biased, using few human labels.
2. Quantify each judge's error by task and failure type, so a team knows when a judge is safe to use alone.
3. Make each human label count: choose which episodes to label so the interval narrows fastest.
4. Explain failures: where (conditions), how (failure types and clusters) and when (onset in the trajectory).
5. Close the loop: rank what to collect or fix next, and gate new checkpoints in CI.
6. Serve robots and agents with one core, so the same statistics and code apply to both.

## Non-goals (v0)

- Training or running policies. The engine evaluates other people's rollouts.
- Being a success detector. The engine runs and audits judges; it does not compete with them.
- LLM tracing and observability. Other products do that; the engine reads their exports.
- A hosted multi-tenant service. v0 is a library and CLI over a local workspace. The hosted design is sketched in `system-design.md`.
- Simulation and world-model evaluation. Auditing simulator-versus-real agreement is a later module.

## Users and the jobs they hire it for

| User | Job | What they run |
| --- | --- | --- |
| Robot-learning engineer | "Did checkpoint 12 really beat checkpoint 9?" | `estimate`, `compare`, `gate` |
| Same engineer, weekly | "Why does it fail and what data do I collect next?" | `analyze`, `recommend` |
| Team lead choosing a judge | "Can I stop hand-labelling and trust the VLM?" | `null-test`, `audit` (which also prints each judge's worth in labels) |
| Agent / RL-environment team | "How often does our grader accept wrong answers?" | Same commands through the JSONL adapter |

## Key decisions

### 1. One estimator for every sampling design: a generalised difference estimator with inverse-probability weights

The engine estimates a mean outcome (success rate) from judge predictions on every episode plus human labels on a subset. It uses prediction-powered inference (PPI, Angelopoulos et al. 2023) in the form that also covers non-uniform, active label selection (Zrnic and Candès 2024).

For episodes $i = 1..N$ with judge prediction $h_i \in [0, 1]$, label indicator $\xi_i$, label $Y_i$ and inclusion probability $\pi_i$:

```math
\hat\theta_\lambda = \frac{1}{N}\sum_{i=1}^{N} \lambda h_i \;+\; c \;+\; \frac{1}{N}\sum_{i=1}^{N} \frac{\xi_i}{\pi_i}\,\big(Y_i - \lambda h_i - c\big)
```

- $c$ is the inverse-probability-weighted mean residual on the labelled set. Any fixed $c$ keeps the estimator unbiased because $E[\xi_i/\pi_i] = 1$; the weighted mean makes the variance small.
- $\lambda \in [0, 1]$ is chosen to minimise the estimated variance (PPI++, Angelopoulos et al. 2023). $\lambda = 0$ gives the labels-only estimate; a useless judge is ignored automatically, so adding a judge can never make the interval much worse.
- Variance has two parts: the sampling variance of the labelled residuals (Poisson-sampling Horvitz-Thompson form) and the variance of the outcome itself across the population of rollouts:

```math
\widehat{V} = \frac{1}{N^2}\sum_{i} \xi_i\,\frac{1-\pi_i}{\pi_i^2}\,\big(Y_i - \lambda h_i - c\big)^2 \;+\; \frac{\tilde\theta(1-\tilde\theta)}{N}
```

- The interval is a Wilson interval at the effective sample size $n_{\text{eff}} = \tilde\theta(1-\tilde\theta)/\widehat V$, with a Korn-Graubard degrees-of-freedom adjustment for few labels. This behaves well at success rates near 0 or 1, where robot evaluations often sit. $\tilde\theta$ is the estimate shrunk by two pseudo-successes and two pseudo-failures so the variance never collapses to zero.
- Uniform random labels are the special case $\pi_i = n/N$, which reduces to standard PPI.
- **Labelling happens in rounds, and each round is a phase of the design.** Round $k$ samples only from episodes still unlabelled when it runs; episodes labelled before it are known values to it ($\pi = 1$). Each round therefore gives its own unbiased estimate $\hat T_k$ of the total over the episodes it covers. Its error has mean zero given every earlier round, so the rounds' errors are uncorrelated, and the engine averages them with weights $q_k \propto 1 / \sum_{\text{candidates}} (1-\pi_i)/\pi_i$. Those weights are fixed by the design before any label is seen, which keeps the average unbiased; its variance is $\sum_k q_k^2 \widehat V_k$. Scoring only the newest round wastes the earlier ones, and reusing each label's first-round weight counts the population once per round. Both were tried; see Validation results.
- **The judge weight is fitted once per scope.** Inside a slice, $\lambda$ is not refitted: a slice can hold a handful of randomly sampled labels, and when they happen to be all failures the variance at $\lambda = 0$ looks like zero and the fit drops the judge (a planted 24% slice read 4% that way).

**Why this and not the alternatives:** the Rogan-Gladen correction needs sensitivity and specificity to transfer exactly and gives poor intervals at small $n$. A Bayesian latent-class model is attractive but slower, harder to explain to a sceptical ML team, and sensitive to priors. Plain Wilson intervals on labels alone ignore the judge and waste most of the data. The difference estimator is unbiased by construction, needs no model of the judge, and degrades gracefully.

**Reported "judge value":** $n_{\text{eff}} - n_{\text{labels}}$, the number of extra human labels the judge is worth. This is the number a team needs to decide whether a judge earns its cost.

### 2. Active labelling with recorded inclusion probabilities

The variance-optimal labelling probability is proportional to $\sqrt{E[(Y_i - h_i)^2 \mid X_i]}$ (Zrnic and Candès 2024). The engine estimates that conditional error from what it knows: a calibrated probability when enough labels exist, else the judge's estimated error rate for that verdict, else uniform; disagreement between judges raises it.

Pure uncertainty sampling has a blind spot: where the judge is confidently wrong, its uncertainty is low, so those episodes are almost never labelled and their bias goes uncorrected. The engine therefore spends 30% of each batch uniformly (defensive sampling) and 70% in proportion to the uncertainty, caps probabilities at 1, and draws by systematic sampling, which gives an exact batch size. Every unlabelled episode in scope is a candidate, including ones chosen in an earlier round and never labelled. **Every candidate's probability is recorded**, so later estimates can weight correctly. If a round's sheet comes back incomplete, the missing labels are treated as missing at random within the round, and the report says so. Labels the engine did not ask for are treated as a uniform random sample of the episodes no round covers, and the report says that too.

The labelling sheet never shows judge verdicts, so labellers are not anchored by the judge they are auditing.

### 3. A cross-fitted calibration model of the judges and the episode conditions, chosen in advance

The judge signal $h$ is a logistic model on every judge's log-odds plus the conditions each episode ran under (one column per category, numeric conditions standardised), fitted on the labels with weights for how many episodes each label stands for. The conditions matter because judges are wrong in specific conditions, and often together: two VLMs that both pass failures in dim light cannot vote that bias away, but a model that sees the lighting can learn it.

Using a model fitted on the same labels inside the estimator would bias it, so the engine cross-fits: each labelled episode gets a prediction from a model that never saw it, and unlabelled episodes get the average of the fold models (cross-prediction-powered inference, Zrnic and Candès 2024). The estimate stays unbiased whatever the model learns. With fewer than 12 labels, or fewer than three of either outcome, it uses the raw judge that agrees most with the labels.

The choice of signal is fixed in advance rather than made by comparing estimated variances. Picking the tightest-looking of several signals on the same labels lowered coverage from 0.95 to 0.93 in simulation and bought no width. The audit still reports what every signal is worth in labels.

### 4. Failure analysis uses the corrected outcomes, not raw judge verdicts

Slice discovery runs the same estimator inside each slice and tests each slice against its complement, with Benjamini-Hochberg control of the false discovery rate. A condition and its complement (`position = near` and `position = far`, `x <= t` and `x > t`) are one hypothesis and count once. A slice with no labels is reported as uncorrected and never marked significant. Clustering and onset localisation run on failures, where "failure" means a human label of failure or, for unlabelled episodes, a calibrated failure probability below 0.5.

Onset localisation builds a success envelope from successful trajectories of the same task (time-normalised to 100 progress points, per-joint mean and spread) and reports the first point where a failed trajectory leaves the envelope for five consecutive points. It also records the failure's signature: for each joint, the mean signed deviation from the envelope after the onset. This is deliberately simple; dynamic time warping is a later upgrade.

Failures are clustered by how they went wrong (the signatures and onset), not by whole-episode summaries such as duration, which barely separate a missed grasp from a slip. Each group is then described by the conditions over-represented in it. k is chosen by silhouette among partitions whose every group holds at least 5% of failures, so one outlier cannot form a group. A group of "failures" that never leave the success envelope is reported as likely judge false rejects, to label first.

### 5. Recommendations are ranked by expected gain in overall success

A weak slice that covers 30% of rollouts and trails the rest by 0.25 is worth more than a tiny slice at zero. The engine ranks by share times gap, and attaches evidence (estimates and intervals) to each recommendation. It also says when the bottleneck is measurement (label more), the judge (fix or replace it), or data (collect in this slice, or harvest these successful rollouts as demonstrations).

### 6. Local workspace on SQLite

A workspace is a folder with one SQLite file and per-episode trajectory arrays. SQLite needs no server, handles hundreds of thousands of episodes, and makes the hosted version a schema port rather than a rewrite. Imports are idempotent: re-importing the same dataset updates rather than duplicates.

## Validation results (7 Dec 2026)

The statistics are tested against a simulator where the truth is known. It has two checkpoints with planted weak conditions (cylinders, far starts), four failure modes with distinct joint signatures and onsets, and two judges with different blind spots (one passes grasp slips, the other placement misses) plus a shared one (both pass failures in dim light). The simulator hides the truth and plays the human labeller.

Coverage and width over 400 simulated evaluations, 300 rollouts each, labelled in rounds of 30, against the true success rate:

| Labels | Coverage of 95% interval | Half-width | Bias | Labels-only half-width |
| --- | --- | --- | --- | --- |
| 30 (one round) | 0.950 | 13.9% | −0.002 | 17.2% |
| 60 (two rounds) | 0.950 | 10.0% | 0.000 | 12.5% |
| 90 (three rounds) | 0.955 | 8.4% | 0.000 | 10.3% |
| 120 (four rounds) | 0.950 | 7.4% | +0.001 | 9.0% |

The floor at 300 rollouts is about ±5.7%, set by the rollouts themselves rather than the labels. Other results:

| Property | Result |
| --- | --- |
| Planted weak slice (cylinders, true 24%) | Interval covers the truth in 96% of runs; found significant in 96% at 120 labels and about 70% at 60 |
| Slices with no real effect | At most 2 significant slices across 6 simulated policies with no effect (unit test) |
| Failure clusters | Recover all four failure modes, each group 100% one true failure type; a fifth group held 22 true successes the judge signal called failures, flagged as likely judge false rejects because none leaves the success envelope |
| Onset localisation | Median onset per failure type within 0.04 of the planted value (0.16, 0.36, 0.58, 0.89 against 0.15, 0.35, 0.55, 0.85) |
| Defensive sampling and condition-aware calibration, with a shared judge blind spot | Coverage 0.975 against 0.935 without them, error (RMSE) 0.060 against 0.066, weak slice found 38 of 60 times against 31 |
| Gate | Passes the better checkpoint (exit 0), fails the reverse (exit 1), fails a candidate that improves overall but regresses in a pinned slice |

Two designs failed validation and were replaced. Scoring only the newest labelling round made the interval wider after every extra round. Choosing the judge signal by smallest estimated variance lowered coverage to 0.93.

The real run uses a public SO-101 dataset (`lerobot/svla_so101_pickplace`), with truncated and static-frame episodes as failures of known truth and Claude as a VLM judge, run headless on video frames. Its results are in the README.

## Risks in the design

- **Labels that are not a random sample bias every estimate.** The engine records its own sampling; it cannot fix a sheet where someone labelled only the interesting failures. The report flags labels without recorded probabilities.
- **Judge error that differs by policy.** Corrections borrowed from one policy's labels do not transfer to another. The engine estimates per policy and runs a heterogeneity test on judge error across policies.
- **Small label counts.** With fewer than about 10 labels the intervals are honest but wide. The engine reports how many labels a decision needs.
- **Judges that are confidently wrong.** Uncertainty sampling rarely labels them. Defensive sampling and condition-aware calibration limit the damage, but a blind spot tied to nothing the engine can see (no condition, no disagreement between judges) is only found as fast as uniform sampling finds it.
- **Videos that hold many episodes.** In LeRobot v3 an episode's end timestamp is exclusive; the frame at it already belongs to the next episode, after the scene reset. Showing it to a judge turns every success into a failure. Frame extraction stops one frame earlier.
- **Constructed failures are easier than real ones.** Truncated or static-frame episodes measure a judge's dark current, not its accuracy on subtle failures. They are reported separately.

## Milestones

| Milestone | Content | Date |
| --- | --- | --- |
| v0 | This design: estimator, audit, active labelling, calibration, failure analysis, recommendations, gate, LeRobot and JSONL adapters, command judges, reports | 7 Dec 2026 (done) |
| v0.1 | SO-101 benchmark: 200+ labelled episodes, three or more VLM judges | 2 Feb 2027 |
| v0.2 | PyPI release, docs site, worked example | 7 Mar 2027 |
| v1 | Dynamic-time-warping localisation, video failure clips in reports, sim-versus-real audit | mid 2027 |

## References

- Angelopoulos, Bates, Fannjiang, Jordan, Zrnic. Prediction-powered inference. Science, 2023.
- Angelopoulos, Duchi, Zrnic. PPI++: efficient prediction-powered inference. arXiv 2311.01453.
- Zrnic, Candès. Active statistical inference. ICML 2024.
- Zrnic, Candès. Cross-prediction-powered inference. PNAS 2024.
- Korn, Graubard. Confidence intervals for proportions with small expected number of positive counts estimated from survey data. Survey Methodology, 1998.
- Benjamini, Hochberg. Controlling the false discovery rate. JRSS B, 1995.
- Hesterberg. Weighted average importance sampling and defensive mixture distributions. Technometrics, 1995.
