from __future__ import annotations

import html
import math
import re
from datetime import date
from typing import Any

from .analyze import analyze
from .improve import gate, judge_values_for, load_suite, recommend
from .measure import audit, estimate, labeller_agreement
from .store import Workspace
from .types import Scope


def pct(x: float | None, digits: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}%}"


def ci(lo: float, hi: float) -> str:
    if math.isnan(lo) or math.isnan(hi):
        return "n/a"
    return f"{lo:.0%} to {hi:.0%}"


def build_report(
    ws: Workspace, scope: Scope, judges: list[str] | None = None, baseline: str | None = None
) -> dict[str, Any]:
    """Every layer's output for one scope, as plain data."""
    est = estimate(ws, scope, judges)
    audits = audit(ws, scope, judges)
    analysis = analyze(ws, scope, judges)
    recs = recommend(ws, scope, judges, est, audits, analysis)
    gate_result = None
    if baseline and scope.policy:
        gate_result = gate(ws, baseline, scope.policy, scope.task, judges, load_suite(ws)).to_dict()
    return {
        "scope": scope.__dict__,
        "date": date.today().isoformat(),
        "estimate": est.to_dict(),
        "judge_values": judge_values_for(ws, scope, judges),
        "audits": [a.to_dict() for a in audits],
        "analysis": analysis.to_dict(),
        "recommendations": [r.to_dict() for r in recs],
        "gate": gate_result,
        "labeller_agreement": labeller_agreement(ws),
    }


def _table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "None.\n"
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def to_markdown(r: dict[str, Any]) -> str:
    s = Scope(**r["scope"])
    est = r["estimate"]
    e = est["estimate"]
    lines = [f"# Evaluation report: {s.describe()}", "", f"Generated {r['date']} by grader-engine.", ""]

    lines += ["## Success rate", ""]
    if e["n_labels"]:
        lines.append(
            f"**{pct(e['value'])} (95% CI {ci(e['ci_low'], e['ci_high'])})**, corrected for judge error, from "
            f"{e['n_episodes']} episodes and {e['n_labels']} human labels ({est['design']} labelling), "
            f"using {est['predictor']}."
        )
    else:
        lines.append(
            f"**{pct(e['value'])}, uncorrected.** No human labels yet: this is the judges' mean success probability."
        )
    lines.append("")
    rows = [["Corrected (judge + labels)", pct(e["value"], 1), ci(e["ci_low"], e["ci_high"]), f"{e['n_eff']:.0f}"]]
    if est["labels_only"]:
        lo = est["labels_only"]
        rows.append(["Labels only", pct(lo["value"], 1), ci(lo["ci_low"], lo["ci_high"]), f"{lo['n_eff']:.0f}"])
    for judge, rate in est["judge_rates"].items():
        rows.append([f"Judge raw: {judge}", pct(rate, 1), "biased, no interval", ""])
    lines.append(_table(["Method", "Success", "95% CI", "Effective n"], rows))
    if e["n_labels"]:
        lines.append(
            f"The judge signal is worth about **{est['judge_value']:.0f} extra human labels** on this scope.\n"
        )
    for w in est["warnings"]:
        lines.append(f"- {w}")
    lines.append("")

    lines += ["## Judges", ""]
    rows = []
    for a in r["audits"]:
        dark = ", ".join(f"{d['transform']} {pct(d['passed']['value'])}" for d in a["dark_current"]) or "not tested"
        rows.append(
            [
                a["judge"],
                a["trust"],
                f"{pct(a['false_accept']['value'])} ({ci(a['false_accept']['ci_low'], a['false_accept']['ci_high'])})",
                f"{pct(a['false_reject']['value'])} ({ci(a['false_reject']['ci_low'], a['false_reject']['ci_high'])})",
                "n/a" if math.isnan(a["kappa"]) else f"{a['kappa']:.2f}",
                f"{a['judge_value']:.0f}",
                dark,
            ]
        )
    lines.append(
        _table(
            ["Judge", "Trust", "False accept", "False reject", "Kappa", "Worth (labels)", "Passes null episodes"], rows
        )
    )
    for a in r["audits"]:
        if a["by_failure_type"]:
            lines += [f"**{a['judge']}: share of each failure type it wrongly passed**", ""]
            lines.append(
                _table(
                    ["Failure type", "Labelled", "Passed by judge", "95% CI"],
                    [
                        [
                            d["failure_type"],
                            d["n"],
                            pct(d["missed"]["value"]),
                            ci(d["missed"]["ci_low"], d["missed"]["ci_high"]),
                        ]
                        for d in a["by_failure_type"]
                    ],
                )
            )
        for reason in a["reasons"]:
            lines.append(f"- {a['judge']}: {reason}")
        lines.append("")
    if r["judge_values"]:
        lines += ["**What each judge is worth in labels**", ""]
        lines.append(
            _table(
                ["Judge", "Effective n", "Extra labels", "Interval ±"],
                [
                    [v["judge"], f"{v['n_eff']:.0f}", f"{v['gain']:.0f}", pct(v["half_width"], 1)]
                    for v in r["judge_values"]
                ],
            )
        )

    an = r["analysis"]
    lines += [
        "## Failures",
        "",
        f"About {an['n_failures']} failures (labelled, or judged below 0.5 where unlabelled).",
        "",
    ]
    if an["taxonomy"]:
        lines.append(_table(["Failure type (labelled)", "Count"], [[k, v] for k, v in an["taxonomy"].items()]))
    sl = [x for x in an["slices"] if x["corrected"]][:10]
    lines += ["**Where it fails: conditions compared with the rest**", ""]
    lines.append(
        _table(
            ["Condition", "Episodes", "Success", "Rest", "Difference", "Significant"],
            [
                [
                    x["describe"],
                    x["n_episodes"],
                    f"{pct(x['estimate']['value'])} ({ci(x['estimate']['ci_low'], x['estimate']['ci_high'])})",
                    pct(x["rest"]["value"]),
                    f"{x['diff']['diff']:+.0%}",
                    "yes" if x["significant"] else "no",
                ]
                for x in sl
            ],
        )
    )
    cl = an["clusters"]
    lines += ["**Failures that look alike**", ""]
    for c in cl["clusters"]:
        types = (
            ", ".join(f"{k} {v}" for k, v in sorted(c["failure_types"].items(), key=lambda kv: -kv[1])) or "unlabelled"
        )
        traits = "; ".join(c["distinctive"]) or "no single distinctive feature"
        lines.append(
            f"- Group {c['id']}: {c['size']} failures ({types}). {traits}. Watch: {', '.join(c['representatives'])}"
        )
    for note in cl["notes"]:
        lines.append(f"- {note}")
    loc = an["localization"]
    lines += ["", "**When failures start** (first point a trajectory leaves the envelope of successful runs)", ""]
    if loc["stages"]:
        lines.append(_table(["Stage", "Failures"], [[k, v] for k, v in loc["stages"].items()]))
    if loc["by_failure_type"]:
        lines.append(
            _table(
                ["Failure type", "Median onset (share of episode)"],
                [[k, pct(v)] for k, v in loc["by_failure_type"].items()],
            )
        )
    for note in loc["notes"]:
        lines.append(f"- {note}")

    lines += ["", "## What to do next", ""]
    for i, rec in enumerate(r["recommendations"], start=1):
        lines.append(f"{i}. **{rec['title']}** ({rec['kind']}). {rec['detail']}")
        if rec["episode_ids"]:
            shown = ", ".join(rec["episode_ids"][:8]) + (" ..." if len(rec["episode_ids"]) > 8 else "")
            lines.append(f"    Episodes: {shown}")
    lines.append("")

    if r["gate"]:
        g = r["gate"]
        lines += ["## Gate against the baseline", "", f"**{g['verdict'].upper()}**", ""]
        lines += [f"- {reason}" for reason in g["reasons"]]
        lines.append("")
        lines.append(
            _table(
                ["Check", "Decision", "Baseline", "Candidate", "Difference (95% CI)"],
                [
                    [
                        c["name"],
                        c["decision"],
                        pct(c["baseline"]),
                        pct(c["candidate"]),
                        f"{c['diff']:+.0%} ({c['ci_low']:+.0%} to {c['ci_high']:+.0%})",
                    ]
                    for c in g["checks"]
                ],
            )
        )
    if r["labeller_agreement"]:
        lines += ["## Labeller agreement", ""]
        lines.append(
            _table(
                ["Labellers", "Shared", "Outcome agreement", "Kappa", "Failure-type agreement"],
                [
                    [
                        " and ".join(x["labellers"]),
                        x["n_shared"],
                        pct(x["outcome_agreement"]),
                        f"{x['outcome_kappa']:.2f}",
                        pct(x["failure_type_agreement"]),
                    ]
                    for x in r["labeller_agreement"]
                ],
            )
        )
    return "\n".join(lines).rstrip() + "\n"


_STYLE = """body{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#1d1d1f}
h1{font-size:24px}h2{font-size:19px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;margin:8px 0 16px;font-size:13.5px}th,td{border:1px solid #ddd;padding:4px 8px;text-align:left}
th{background:#f4f4f2}code{background:#f4f4f2;padding:1px 4px;border-radius:3px}"""


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def to_html(markdown: str, title: str = "Evaluation report") -> str:
    """Render the subset of Markdown that `to_markdown` writes."""
    out: list[str] = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            out.append("<table><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in block[0]) + "</tr>")
            out += ["<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>" for row in block[2:]]
            out.append("</table>")
            continue
        if line.startswith("# "):
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("- "):
            out.append(f"<ul><li>{_inline(line[2:])}</li></ul>")
        elif re.match(r"\d+\. ", line):
            out.append(f"<p>{_inline(line)}</p>")
        elif line.startswith("    "):
            out.append(f"<p style='margin-left:24px'>{_inline(line.strip())}</p>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
        i += 1
    body = "\n".join(out).replace("</ul>\n<ul>", "\n")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{_STYLE}</style></head><body>{body}</body></html>"
