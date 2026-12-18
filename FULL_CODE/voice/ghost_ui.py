"""Streamlit integration and standalone, self-contained investigation files."""
from html import escape
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from voice.ghost import TOOLS, configured_key
from voice.ghost_jobs import DEMO_NAME, schedule, start_demo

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


def _store(job):
    count = job.demo_count if job else 0
    detected = job and job.detected
    status = "Warning detected" if detected else "Checking messages" if count else "Original week"
    if detected:
        status = "Refrigeration warning"
    state = "gm-hot" if detected else "gm-warm" if count else ""
    return f"""<div class="gm gm-scene {state}">
    <div><div class="gm-label">SIMULATION · 21 SEP 2026</div>
    <div class="gm-heading">{DEMO_NAME}</div><div>{status} · {count} sample messages added</div></div>
    <div class="gm-shop" aria-hidden="true"><div class="gm-signal"></div><div class="gm-roof"></div>
    <div class="gm-awning"></div><div class="gm-window"></div><div class="gm-door"></div></div></div>"""


def _show_job(job, uid, demo=False):
    pending = not (job.report or job.error)

    @st.fragment(run_every=0.35 if pending else None)
    def progress():
        if pending and (job.report or job.error):
            st.rerun()
        if demo:
            st.html(_store(job))
        if job.error:
            st.warning(job.error)
        elif job.report:
            r = job.report
            st.html(report_html(r))
            if not job.saved and not demo:
                st.caption("Local storage unavailable. Download this report to keep it.")
            name = f"{'simulation' if demo else 'investigation'}_{r['week']}_{r['store_id']}_{r['issue_id']}"
            with st.container(horizontal=True):
                st.download_button("Download investigation", download_html(r), f"{name}.html", "text/html",
                                   key=f"gm_html_{uid}", on_click="ignore", icon=":material/download:")
                st.download_button("JSON", json.dumps(r, ensure_ascii=False, indent=2), f"{name}.json",
                                   "application/json", key=f"gm_json_{uid}", on_click="ignore")
        else:
            completed = list(job.activity)
            status = f"{esc(job.current)}…" if job.current else f"{len(completed)} steps complete"
            preview = ""
            if job.preview and any(label == TOOLS["staff"] for label, _ in completed):
                fid, body = job.preview
                preview = f'<div class="gm-conclusion"><b>Simulated shift note · {esc(fid)}</b><div>{esc(body)}</div></div>'
            st.html(f'<div class="gm"><div class="gm-live"><i></i>{status}</div>{preview}{_steps(completed)}</div>')
    progress()


def investigations(data, alerts, dataset, db_path, *, uid, expanded=True):
    if alerts.empty:
        return
    records = alerts.to_dict("records")
    for index, alert in enumerate(records):
        # Retain the result through the fragment-to-page rerun even if storage is read-only.
        slot = f"gm_job_{uid}_{index}"
        identity = (dataset, alert["as_of_week_start"], alert["store_id"], alert["issue_type_id"],
                    alert["evidence_feedback_ids"], bool(configured_key()))
        previous, job = st.session_state.get(slot, (None, None))
        if previous != identity:
            job = schedule(data, alert, dataset, db_path)
            st.session_state[slot] = (identity, job)
        with st.expander(f"Ghost Manager · {job.title}", icon=":material/travel_explore:",
                         expanded=expanded and index == 0):
            if job.report and job.report["mode"] == "Offline" and configured_key():
                if st.button("Retry with Gemini", key=f"gm_retry_{uid}_{index}"):
                    job = schedule(data, alert, dataset, db_path, refresh=True)
                    st.session_state[slot] = (identity, job)
            if job.saved:
                st.session_state.pop(slot, None)
            _show_job(job, f"{uid}_{index}")


def reset_demo():
    job = st.session_state.pop("gm_demo", None)
    if job:
        job.cancelled = True


def demo():
    job = st.session_state.get("gm_demo")
    st.subheader("Ghost Manager", anchor=False)
    st.caption("Try a refrigeration incident on a separate copy of the original data. Six reviews and six shift notes will go through the real classifier and warning finder.")
    if not job:
        st.html(_store(None))
        if configured_key():
            st.caption("Gemini receives summary counts, topic labels and anonymous references. Original messages stay on this computer.")
        else:
            st.caption("Offline checks are available. Add GHOST_MANAGER_API_KEY to the private .env file for Gemini.")
        st.button("Simulate new incident", key="gm_start", type="primary", icon=":material/play_arrow:",
                  on_click=_start_demo)
    else:
        with st.expander("Live investigation · Gariahat", expanded=True, icon=":material/travel_explore:"):
            _show_job(job, "demo", demo=True)
        st.button("Reset simulation", key="gm_reset", on_click=reset_demo)


def _start_demo():
    st.session_state["gm_demo"] = start_demo()
