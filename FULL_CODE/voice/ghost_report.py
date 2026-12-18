"""Ghost Manager investigation reports as self-contained HTML, for downloads. No web framework needed."""
from html import escape
from pathlib import Path

import pandas as pd

from voice.ghost import TOOLS

CSS = Path(__file__).resolve().parents[1] / "ui" / "ghost.css"
CHANNELS = {"in_app": "App", "call_centre_ticket": "Customer call", "online_review": "Review",
            "staff_shift_note": "Shift note"}


def esc(value):
    return escape(str(value))


def _steps(pairs):
    return "".join(f'<div class="gm-step"><b>✓</b><span>{esc(name)}</span><small>{esc(value)}</small></div>'
                   for name, value in pairs)


def _chart(report):
    history = report["history"] + [dict(week=report["week"], mentions=report["mentions"])]
    peak = max(x["mentions"] or 0 for x in history)
    bars = []
    for i, item in enumerate(history):
        n = item["mentions"]
        day = pd.Timestamp(item["week"]).strftime("%d %b")
        title = f"{day} · {n if n is not None else 'No feedback'}"
        bars.append(f'<div class="gm-bar" title="{title}" aria-label="{title}">'
                    f'<span>{n if n is not None else "–"}</span><i style="height:{(n or 0)/peak*64:.2f}px;'
                    f'animation-delay:{i*30}ms"></i></div>')
    return (f'<div class="gm-bars">{"".join(bars)}</div><div class="gm-axis">'
            f'<span>{pd.Timestamp(history[0]["week"]):%d %b}</span><span>Weekly mentions</span>'
            f'<span>{pd.Timestamp(report["week"]):%d %b}</span></div>')


def report_html(r):
    ordered = sorted(r["evidence"], key=lambda e: (e["id"] not in r["citations"], e["channel"] != "staff_shift_note"))
    evidence = []
    for e in ordered:
        channel = CHANNELS.get(e["channel"], e["channel"])
        tag = " · Cited" if e["id"] in r["citations"] else ""
        if r["simulated"] and e["id"].startswith("DEMO-"):
            tag += " · Simulated"
        evidence.append(f'<details><summary><b>{esc(e["id"])}</b> · {esc(channel)} · '
                        f'{pd.Timestamp(e["date"]):%d %b, %H:%M}{tag}</summary><div class="gm-message">{esc(e["text"])}</div></details>')
    findings = {s["tool"]: s["finding"] for s in r["steps"]}
    steps = _steps((TOOLS[k], v) for k, v in findings.items())
    peers = r["comparison"]
    detail = f'{peers["peer_mentions"]} of {peers["peer_total"]} messages at other stores of the same format in the region.'
    baseline = f' · {r["expected"]:.1f} expected' if "expected" in r else ""
    kind = "Simulation · " if r["simulated"] else ""
    date = pd.Timestamp(r["week"]).strftime("%d %b %Y")
    action = ". ".join(part[:1].upper()+part[1:] for part in r["action"].split("; "))
    return f"""<div class="gm">
    <div class="gm-line"><span>{kind}Week of {date}</span><span>✓ {esc(r['mode'])} investigation complete</span></div>
    <div class="gm-grid">
      <div><div class="gm-heading">{esc(r['issue'])}</div><div class="gm-location">{esc(r['store'])}</div>
      <div class="gm-count">{r['mentions']} mentions{baseline}</div>
      <div>{esc(findings['customers'])} · {esc(findings['staff'])}</div></div>
      <div class="gm-chart"><b>{esc(findings['history'])}</b>{_chart(r)}</div>
    </div>
    <div class="gm-conclusion"><b>Possible cause · Unconfirmed</b><div>{esc(r['hypothesis'])}</div></div>
    <div class="gm-action"><b>Next step · {esc(r['owner'])}</b><div>{esc(action.rstrip('.'))}.</div></div>
    <details><summary>Evidence · {len(evidence)} original messages</summary>
    <div class="gm-sources">{''.join(evidence)}</div></details>
    <details><summary>Investigation activity · {len(r['steps'])} checks</summary>{steps}
    <div class="gm-note">{esc(detail) if peers['stores'] else ''} A dash on the chart means no store feedback.
    Possible incidents group messages about one issue within seven days. Repeated text alone cannot confirm a duplicate.
    <br>Verification · {esc(r['verification'])}<br>{esc(r['reason'])}</div></details></div>"""


def download_html(report):
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Ghost Manager investigation</title><style>body{font:16px system-ui;max-width:850px;margin:32px auto;padding:0 18px;color:#132f29}'
            + CSS.read_text(encoding="utf-8") + '</style><body><h2>Ghost Manager</h2>'
            + report_html(report).replace("<details>", "<details open>") + '</body></html>')
