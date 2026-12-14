from __future__ import annotations

import argparse
import io
import json
import math
import shlex
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .adapters import export_jsonl, import_jsonl, import_lerobot
from .analyze import analyze
from .improve import build_suite, gate, judge_values_for, load_suite, propose_labels, read_sheet, recommend, write_sheet
from .judges import CommandJudge, claude_judge, make_null_episodes, run_judge
from .judges.command import AGENT_PROMPT, ROBOT_PROMPT
from .measure import audit, compare, estimate, judge_drift
from .report import build_report, ci, pct, to_html, to_markdown
from .sim import SimTruth, fill_sheet, simulate
from .store import Workspace
from .types import Scope


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, float) and math.isnan(o):
        return None
    return str(o)


def _dump(obj: Any) -> None:
    print(json.dumps(obj, indent=1, default=_json_default))


def _scope(args: argparse.Namespace, kind: str = "real") -> Scope:
    return Scope(
        policy=getattr(args, "policy", None), task=getattr(args, "task", None), kind=getattr(args, "kind", None) or kind
    )


def _parse_episodes(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def cmd_init(args: argparse.Namespace) -> int:
    Workspace.create(args.ws).close()
    print(f"Workspace ready at {args.ws}")
    return 0


def cmd_status(ws: Workspace, args: argparse.Namespace) -> int:
    rows = ws.conn.execute(
        "SELECT policy, kind, COUNT(*) AS n FROM episodes GROUP BY policy, kind ORDER BY policy, kind"
    ).fetchall()
    print("Episodes:")
    for r in rows:
        print(f"  {r['policy']:<28} {r['kind']:<22} {r['n']}")
    print("Judges:")
    for j in ws.judges():
        print(f"  {j['judge']}@{j['version']:<10} {j['n']} verdicts")
    gold = ws.gold_labels()
    human = sum(1 for lb in gold.values() if lb.labeller not in ("construction",))
    print(f"Labels: {human} episodes labelled ({len(ws.labels())} label rows)")
    print(f"Labelling rounds: {ws.conn.execute('SELECT COUNT(*) FROM rounds').fetchone()[0]}")
    return 0


def _parse_attr(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"--attr {text!r} must look like key=value")
    return key.strip(), value.strip()


def cmd_import_lerobot(ws: Workspace, args: argparse.Namespace) -> int:
    attrs = json.loads(Path(args.attributes).read_text()) if args.attributes else None
    res = import_lerobot(
        ws,
        args.source,
        args.policy,
        name=args.name,
        attributes=attrs,
        episodes=_parse_episodes(args.episodes),
        outcome=args.outcome,
        task=args.task,
        common=dict(_parse_attr(a) for a in args.attr),
        download=not args.no_download,
        audit_labels=args.audit_labels,
    )
    print(f"Imported {res.n_episodes} episodes from {res.dataset} (LeRobot {res.version}); {res.n_labels} labels.")
    for w in res.warnings:
        print(f"  warning: {w}")
    return 0


def cmd_import_jsonl(ws: Workspace, args: argparse.Namespace) -> int:
    counts = import_jsonl(ws, args.file, system=args.system)
    print(f"Imported {counts['episodes']} episodes, {counts['verdicts']} verdicts, {counts['labels']} labels.")
    return 0


def cmd_export_jsonl(ws: Workspace, args: argparse.Namespace) -> int:
    print(f"Wrote {export_jsonl(ws, args.file)} episodes to {args.file}")
    return 0


def cmd_judge(ws: Workspace, args: argparse.Namespace) -> int:
    cameras = args.cameras.split(",") if args.cameras else None
    if args.claude:
        judge = claude_judge(args.model, args.frames, cameras, agent=args.agent, grid=args.grid)
        if args.name:
            judge.name = args.name
    else:
        if not args.command or not args.name:
            print("Give --claude, or both --command and --name.", file=sys.stderr)
            return 2
        prompt = (
            Path(args.prompt_file).read_text(encoding="utf-8")
            if args.prompt_file
            else (AGENT_PROMPT if args.agent else ROBOT_PROMPT)
        )
        judge = CommandJudge(args.name, shlex.split(args.command), prompt=prompt, n_frames=args.frames, cameras=cameras)
    judge.version = args.version or judge.version
    episodes = ws.episodes(_scope(args, "any"))
    if args.limit:
        episodes = episodes[: args.limit]

    def progress(e: Any, res: Any, err: str | None) -> None:
        mark = "error" if err else ("pass" if res.passed else "fail")
        print(f"  {e.id}: {mark}{'  ' + err[:120] if err else ''}", flush=True)

    summary = run_judge(ws, judge, episodes, skip_existing=not args.rejudge, workers=args.workers, on_result=progress)
    print(
        f"{judge.name}@{judge.version}: judged {summary.judged}, skipped {summary.skipped}, errors {len(summary.errors)}"
    )
    return 1 if summary.errors and not summary.judged else 0


def cmd_null_test(ws: Workspace, args: argparse.Namespace) -> int:
    made = make_null_episodes(
        ws, _scope(args), args.transforms.split(","), args.decoy, args.fraction, not args.any_parent, args.limit
    )
    print(
        f"Created {len(made)} null episodes, each labelled a failure by construction. Judge them with `judge --kind null`."
    )
    return 0


def cmd_propose(ws: Workspace, args: argparse.Namespace) -> int:
    prop = propose_labels(ws, _scope(args), args.budget, args.judge, args.seed)
    out = Path(args.out or f"labelling-round-{prop.round_id}.csv")
    write_sheet(ws, prop, out)
    print(
        f"Round {prop.round_id} ({prop.method}): {len(prop.episode_ids)} of {prop.n_candidates} unlabelled episodes chosen."
    )
    print(f"Label them in the browser: grader-engine --ws {ws.root} label --labeller <your name>")
    print(
        f"Or fill in {out} (outcome success/failure, failure_type from: {', '.join(sorted(ws.taxonomy))}) and import-labels it."
    )
    print(f"Then: grader-engine --ws {args.ws} import-labels {out} --labeller <your name>")
    return 0


def cmd_import_labels(ws: Workspace, args: argparse.Namespace) -> int:
    labels = read_sheet(args.sheet, args.labeller, ws.taxonomy)
    ws.add_labels(labels)
    print(f"Imported {len(labels)} labels from {args.sheet} as {args.labeller}.")
    return 0


def cmd_label(ws: Workspace, args: argparse.Namespace) -> int:
    from .labelling import LabelServer, disputed_queue, round_queue, scope_queue, serve

    if args.disputed:
        queue = disputed_queue(ws, _scope(args))
    elif args.policy:
        queue = scope_queue(ws, _scope(args))
    else:
        queue = round_queue(ws, args.round)
    app = LabelServer(ws.root, queue, args.labeller)
    server = serve(app, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(
        f"Labelling {queue.title}: {len(queue.episode_ids)} episodes, as {args.labeller}. Open {url}  (Ctrl+C to stop)"
    )
    if not args.no_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped. Labels are saved as you go; run `estimate` next.")
    finally:
        server.server_close()
    return 0


def _print_estimate(res: Any) -> None:
    e = res.estimate
    if e.n_labels:
        print(f"Success: {pct(e.value, 1)}  (95% CI {ci(e.ci_low, e.ci_high)})  corrected, {res.predictor}")
        if res.labels_only:
            lo = res.labels_only
            print(f"  labels only: {pct(lo.value, 1)} ({ci(lo.ci_low, lo.ci_high)})")
        print(
            f"  {e.n_episodes} episodes, {e.n_labels} labels ({res.design}); effective n {e.n_eff:.0f}; judge worth {res.judge_value:.0f} labels"
        )
    else:
        print(f"Success: {pct(e.value, 1)} uncorrected (judges' mean score; no labels yet)")
    for judge, rate in res.judge_rates.items():
        print(f"  judge raw {judge}: {pct(rate, 1)}")
    for w in res.warnings:
        print(f"  note: {w}")


def cmd_estimate(ws: Workspace, args: argparse.Namespace) -> int:
    res = estimate(ws, _scope(args), args.judge)
    _dump(res.to_dict()) if args.json else _print_estimate(res)
    return 0


def cmd_audit(ws: Workspace, args: argparse.Namespace) -> int:
    audits = audit(ws, _scope(args), args.judge)
    if args.json:
        _dump([a.to_dict() for a in audits])
        return 0
    for a in audits:
        print(f"{a.judge}: {a.trust}  ({a.n_labelled} labelled)")
        print(
            f"  false accept {pct(a.false_accept.value)} ({ci(a.false_accept.ci_low, a.false_accept.ci_high)}), false reject {pct(a.false_reject.value)} ({ci(a.false_reject.ci_low, a.false_reject.ci_high)}), kappa {a.kappa:.2f}, worth {a.judge_value:.0f} labels"
        )
        for row in a.by_failure_type:
            print(f"  passes {pct(row['missed']['value'])} of {row['n']} '{row['failure_type']}' failures")
        for d in a.dark_current:
            print(f"  passes {pct(d['passed']['value'])} of {d['passed']['n']} '{d['transform']}' null episodes")
        for r in a.reasons:
            print(f"  - {r}")
    for v in judge_values_for(ws, _scope(args), args.judge):
        print(f"value: {v['judge']}: effective n {v['n_eff']:.0f} (+{v['gain']:.0f} labels)")
    return 0


def cmd_compare(ws: Workspace, args: argparse.Namespace) -> int:
    res = compare(ws, Scope(args.baseline, args.task), Scope(args.candidate, args.task), args.judge, args.margin)
    if args.json:
        _dump(res.to_dict())
    else:
        print(
            f"{args.baseline}: {pct(res.baseline.estimate.value, 1)}  {args.candidate}: {pct(res.candidate.estimate.value, 1)}"
        )
        print(res.summary())
    return 0


def cmd_drift(ws: Workspace, args: argparse.Namespace) -> int:
    d = judge_drift(ws, args.judge_name, args.old, args.new, _scope(args))
    (
        _dump(d.to_dict())
        if args.json
        else print(
            f"{d.judge} {d.old} -> {d.new}: {d.verdict}. Pass rate {d.pass_rate_change:+.1%} ({d.ci_low:+.1%} to {d.ci_high:+.1%}); "
            f"agreement {d.agreement:.0%}; accuracy {pct(d.accuracy_old)} -> {pct(d.accuracy_new)} on {d.n_labelled} labels"
        )
    )
    return 0


def cmd_analyze(ws: Workspace, args: argparse.Namespace) -> int:
    a = analyze(ws, _scope(args), args.judge)
    if args.json:
        _dump(a.to_dict())
        return 0
    print(f"{a.n_failures} failures; labelled types: {a.taxonomy}")
    for s in [s for s in a.slices if s.significant][:8]:
        print(f"  slice {s.describe}: {pct(s.estimate.value)} vs {pct(s.rest.value)} rest (impact {s.impact:+.1%})")
    for c in a.clusters.clusters:
        print(f"  group {c.id}: {c.size} failures {c.failure_types} {'; '.join(c.distinctive)}")
    print(f"  onset stages: {a.localization.stages}")
    return 0


def cmd_recommend(ws: Workspace, args: argparse.Namespace) -> int:
    recs = recommend(ws, _scope(args), args.judge)
    if args.json:
        _dump([r.to_dict() for r in recs])
        return 0
    for i, r in enumerate(recs, start=1):
        print(f"{i}. [{r.kind}] {r.title}\n   {r.detail}")
    return 0


def cmd_suite(ws: Workspace, args: argparse.Namespace) -> int:
    suite = build_suite(ws, _scope(args), drop=args.drop)
    for c in suite.checks:
        print(f"  {c.name}: baseline {pct(c.baseline)}, {c.min_trials} rollouts to catch a {args.drop:.0%} drop")
    print(f"Saved {len(suite.checks)} checks to the workspace.")
    return 0


def cmd_gate(ws: Workspace, args: argparse.Namespace) -> int:
    res = gate(ws, args.baseline, args.candidate, args.task, args.judge, load_suite(ws), args.tolerance)
    if args.json:
        _dump(res.to_dict())
    else:
        print(f"GATE {res.verdict.upper()}")
        for r in res.reasons:
            print(f"  {r}")
        for c in res.checks:
            print(f"  {c.name}: {c.decision} ({c.diff:+.0%})")
    return res.exit_code


def cmd_report(ws: Workspace, args: argparse.Namespace) -> int:
    report = build_report(ws, _scope(args), args.judge, args.baseline)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".json":
        out.write_text(json.dumps(report, indent=1, default=_json_default), encoding="utf-8")
    else:
        md = to_markdown(report)
        out.write_text(md if out.suffix == ".md" else to_html(md), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def cmd_simulate(ws: Workspace, args: argparse.Namespace) -> int:
    truth = simulate(ws, n_per_policy=args.n, seed=args.seed)
    print(
        f"Simulated {len(truth.outcomes)} rollouts. True success rates: "
        + ", ".join(f"{k} {v:.1%}" for k, v in truth.expected.items())
    )
    return 0


def cmd_simulate_label(ws: Workspace, args: argparse.Namespace) -> int:
    n = fill_sheet(SimTruth.load(ws.root / "truth.json"), Path(args.sheet))
    print(f"Filled {n} rows of {args.sheet} from the simulator's hidden truth.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="grader-engine", description="Trustworthy evaluation for robot policies and AI agents."
    )
    p.add_argument("--ws", default=".grader", help="workspace folder (default .grader)")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def scoped(sp: argparse.ArgumentParser, judges: bool = True) -> argparse.ArgumentParser:
        sp.add_argument("--policy")
        sp.add_argument("--task")
        if judges:
            sp.add_argument("--judge", action="append", help="judge name or name@version; repeat for several")
        sp.add_argument("--json", action="store_true")
        return sp

    sub.add_parser("init")
    sub.add_parser("status")
    sp = sub.add_parser("import-lerobot", help="import a LeRobot dataset (local folder or org/name on the Hub)")
    sp.add_argument("source")
    sp.add_argument("--policy", required=True)
    sp.add_argument("--name")
    sp.add_argument("--attributes", help="JSON file: episode index -> attributes to slice on")
    sp.add_argument("--episodes", help="e.g. 0-9,12")
    sp.add_argument(
        "--outcome", choices=["success", "failure"], help="label every episode so (a set recorded as one or the other)"
    )
    sp.add_argument("--task", help="task text to show judges instead of the dataset's (if it gives the outcome away)")
    sp.add_argument(
        "--attr", action="append", default=[], metavar="KEY=VALUE", help="a condition shared by every episode"
    )
    sp.add_argument("--no-download", action="store_true")
    sp.add_argument(
        "--audit-labels",
        action="store_true",
        help="keep the dataset's own outcome as the attribute dataset_outcome, not a label, to audit it",
    )
    sp = sub.add_parser("import-jsonl")
    sp.add_argument("file")
    sp.add_argument("--system", default="agent")
    sp = sub.add_parser("export-jsonl")
    sp.add_argument("file")
    sp = sub.add_parser("judge", help="run a judge over episodes")
    sp.add_argument("--policy")
    sp.add_argument("--task")
    sp.add_argument("--kind", default="real", help="real, null or any")
    sp.add_argument(
        "--claude", action="store_true", help="Claude through headless Claude Code (your plan, not the API)"
    )
    sp.add_argument("--model", default="sonnet")
    sp.add_argument("--agent", action="store_true", help="judge transcripts instead of video")
    sp.add_argument("--command", help="any command: prompt on stdin, JSON verdict on stdout")
    sp.add_argument("--name")
    sp.add_argument("--version")
    sp.add_argument("--prompt-file")
    sp.add_argument("--frames", type=int, default=8)
    sp.add_argument("--cameras", help="comma-separated camera keys")
    sp.add_argument("--grid", action="store_true", help="show each camera's frames as one tiled image")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--workers", type=int, default=2)
    sp.add_argument("--rejudge", action="store_true")
    sp = sub.add_parser("null-test", help="create null episodes whose correct verdict is failure")
    sp.add_argument("--policy")
    sp.add_argument("--task")
    sp.add_argument("--transforms", default="truncate,static")
    sp.add_argument("--fraction", type=float, default=0.3)
    sp.add_argument("--decoy")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--any-parent", action="store_true", help="derive from any episode, not only labelled successes")
    sp = scoped(sub.add_parser("propose-labels", help="choose the next episodes to label"))
    sp.add_argument("--budget", type=int, required=True)
    sp.add_argument("--out")
    sp.add_argument("--seed", type=int)
    sp = sub.add_parser("import-labels")
    sp.add_argument("sheet")
    sp.add_argument("--labeller", required=True)
    sp = sub.add_parser("label", help="label episodes in the browser: the latest round, or --policy for a whole scope")
    sp.add_argument("--labeller", required=True)
    sp.add_argument("--round", type=int, help="labelling round to work through (default: the latest)")
    sp.add_argument("--policy", help="label every episode of this policy instead of a round")
    sp.add_argument("--task")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--no-browser", action="store_true")
    sp.add_argument(
        "--disputed", action="store_true", help="only episodes where a judge disagrees with the current label"
    )
    scoped(sub.add_parser("estimate"))
    scoped(sub.add_parser("audit"))
    sp = scoped(sub.add_parser("compare"))
    sp.add_argument("--baseline", required=True)
    sp.add_argument("--candidate", required=True)
    sp.add_argument("--margin", type=float, default=0.0)
    sp = scoped(sub.add_parser("drift"), judges=False)
    sp.add_argument("--judge-name", required=True)
    sp.add_argument("--old", required=True)
    sp.add_argument("--new", required=True)
    scoped(sub.add_parser("analyze"))
    scoped(sub.add_parser("recommend"))
    sp = scoped(sub.add_parser("suite", help="build the regression suite from this scope's weak slices"))
    sp.add_argument("--drop", type=float, default=0.15)
    sp = scoped(sub.add_parser("gate", help="exit 0 pass, 1 fail, 2 inconclusive"))
    sp.add_argument("--baseline", required=True)
    sp.add_argument("--candidate", required=True)
    sp.add_argument("--tolerance", type=float, default=0.05)
    sp = scoped(sub.add_parser("report"))
    sp.add_argument("--out", default="report.html", help=".html, .md or .json")
    sp.add_argument("--baseline")
    sp = sub.add_parser("simulate", help="fill the workspace with simulated rollouts and hidden truth")
    sp.add_argument("--n", type=int, default=150)
    sp.add_argument("--seed", type=int, default=0)
    sp = sub.add_parser("simulate-label", help="fill a labelling sheet from the simulator's hidden truth")
    sp.add_argument("sheet")
    return p


COMMANDS = {
    "status": cmd_status,
    "import-lerobot": cmd_import_lerobot,
    "import-jsonl": cmd_import_jsonl,
    "export-jsonl": cmd_export_jsonl,
    "judge": cmd_judge,
    "null-test": cmd_null_test,
    "propose-labels": cmd_propose,
    "label": cmd_label,
    "import-labels": cmd_import_labels,
    "estimate": cmd_estimate,
    "audit": cmd_audit,
    "compare": cmd_compare,
    "drift": cmd_drift,
    "analyze": cmd_analyze,
    "recommend": cmd_recommend,
    "suite": cmd_suite,
    "gate": cmd_gate,
    "report": cmd_report,
    "simulate": cmd_simulate,
    "simulate-label": cmd_simulate_label,
}


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to a legacy code page that cannot print ± or episode names in other scripts.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.cmd == "init":
        return cmd_init(args)
    try:
        ws = Workspace.create(args.ws) if args.cmd == "simulate" else Workspace.open(args.ws)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        return COMMANDS[args.cmd](ws, args)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        ws.close()


if __name__ == "__main__":
    sys.exit(main())
