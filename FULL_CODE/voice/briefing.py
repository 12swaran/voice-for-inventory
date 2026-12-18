"""Presentation for a ranked weekly summary. All calculations use the selected scope."""
from html import escape

import pandas as pd

from voice.actions import get_action_details


def _count(value, noun):
    return f"{value:,} {noun}{'' if value == 1 else 's'}"


def _history(data, week, code):
    weeks = pd.date_range(end=week, periods=6, freq="7D")
    counts = data.loc[data.is_operational.astype(bool) & data.issue_type_id.eq(code), "week_start"].value_counts()
    available = set(data.week_start)
    return [(day, int(counts.get(day, 0)) if day in available else None) for day in weeks]


def _chart(history):
    peak = max(n or 0 for _, n in history) or 1
    prev, now = history[-2][1], history[-1][1]
    change = "No comparison for last week"
    if prev is not None:
        delta = now - prev
        change = f"{abs(delta)} {'more' if delta > 0 else 'fewer'} than last week" if delta else "Same as last week"
    bars = []
    for i, (day, n) in enumerate(history):
        height = 100 * (n or 0) / peak
        bars.append(f"""<div class="z-column" title="Week of {day:%d %b %Y}">
            <div class="z-track"><b>{n if n is not None else '–'}</b>
            <div class="z-bar" style="height:{height:.2f}%;animation-delay:{i*55}ms"></div></div>
            <span>{day:%d %b}</span></div>""")
    note = " · Dash means no data" if any(n is None for _, n in history) else ""
    return f"""<div class="z-chart"><div>Mentions by week{note}</div>
        <div class="z-change">{change}</div><div class="z-plot">{''.join(bars)}</div></div>"""


def _step(row):
    return escape(get_action_details(row.issue_type_id, row.owner_function, row.severity)["step"])


def hero(data, current, week, row):
    history = _history(data, week, row.issue_type_id)
    stores = _count(row.affected_stores, 'store') if row.affected_stores else "Store unknown"
    incidents = current.loc[current.issue_type_id.eq(row.issue_type_id), "incident_id"].nunique()
    groups = f" · {_count(incidents, 'possible incident')}" if incidents else ""
    return f"""<div class="z-wrap"><section class="z-hero">
        <div class="z-call"><div class="z-kicker">First priority <span>Highest severity · {escape(row.severity)}</span></div>
        <div class="z-title" role="heading" aria-level="2">{escape(row.issue_type)}</div>
        <div class="z-impact"><b>{_count(row.complaints, 'mention')}</b>{groups} · {stores}</div>
        <div class="z-owner"><b>{escape(row.owner_function)}</b><div>{_step(row)}</div></div></div>
        {_chart(history)}</section></div>"""


def ranked_list(top, current):
    evidence = current.set_index("feedback_id")
    rows = []
    for rank, row in enumerate(top.head(5).itertuples(), 1):
        fid = row.evidence_ids.split(";")[0]
        sample = evidence.loc[fid]
        store = sample.store_name if pd.notna(sample.store_name) else "Store unknown"
        trend = f"{row.trend_pp:+.1f} pp" if pd.notna(row.trend_pp) else "–"
        stores = escape(row.affected_store_names or "No store identified")
        rows.append(f"""<details class="z-row"><summary>
            <span class="z-rank">{rank:02}</span>
            <span class="z-name"><b>{escape(row.issue_type)}</b><span>{escape(row.owner_function)} · {escape(row.severity.capitalize())}</span></span>
            <span class="z-volume">{_count(row.complaints, 'mention')}</span>
            <span class="z-trend">{trend}</span></summary>
            <div class="z-detail"><b>{escape(row.owner_function)}</b> · {_step(row)}
            <div class="z-quote">“{escape(str(sample.text))}”<div>{escape(str(store))} · {sample.created_at:%d %b} · {escape(fid)}</div></div>
            <div>{_count(row.affected_stores, 'identified store')} · {stores}</div></div></details>""")
    return '<div class="z-wrap"><div class="z-list">' + "".join(rows) + '</div></div>'
