"""Historical playback of feedback composition and evidence-backed alerts."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from voice.actions import get_action_details
from voice.escalation import is_escalated


def series(data, alerts, cutoff, scope):
    end = pd.Timestamp(cutoff)
    data = data[data.week_start <= end]
    if data.empty:
        return []
    weeks = pd.date_range(data.week_start.min(), end, freq="7D")
    alerts = alerts[alerts.store_id.isin(data.store_id_resolved.dropna()) &
                    (pd.to_datetime(alerts.as_of_week_start) <= end)]
    tracks = []

    def add(name, frame, flags):
        by_week = frame.assign(urgent=is_escalated(frame).astype(int)).groupby("week_start")
        counts = by_week.urgent.agg(["size", "sum"]).reindex(weeks, fill_value=0)
        events = {}
        for row in flags.itertuples():
            events.setdefault(row.as_of_week_start, []).append(
                f"{row.store_name} · {row.issue_type} → {row.owner_function} "
                f"({row.observed:.0f} mentions vs {row.expected:.1f} expected)")
        tracks.append(dict(name=name, points=[
            [w.strftime("%d %b"), int(n), int(u), events.get(str(w.date()), [])]
            for w, n, u in counts.itertuples()
        ]))

    add(scope, data, alerts)
    if scope == "All regions":
        for region, frame in data.groupby("region"):
            add(region, frame, alerts[alerts.region == region] if not alerts.empty else alerts)
    for sid in alerts.store_id.unique():
        flags = alerts[alerts.store_id == sid]
        add(f"{flags.store_name.iloc[0]} · {sid}", data[data.store_id_resolved == sid], flags)
    return tracks


def render_rates(data, alerts, week, scope):
    tracks = series(data, alerts, week, scope)
    if tracks:
        payload = json.dumps(tracks, allow_nan=False).replace("<", r"\u003c")
        st.iframe(template("rates").replace("__TRACKS__", payload), height="content", alt="Weekly escalation replay")


def template(name):
    return (Path(__file__).resolve().parents[1] / "ui" / f"{name}.html").read_text(encoding="utf-8")


def replay_data(data, alerts, cutoff, focus_store=None):
    """Build dated issue histories within a reporting scope. Never include a later week."""
    end = pd.Timestamp(cutoff)
    known = data.loc[data.week_start.le(end) & data.store_id_resolved.notna() & data.region.notna()]
    if known.empty:
        return None
    stores = known.drop_duplicates("store_id_resolved").set_index("store_id_resolved")
    scope = known if focus_store is None else known[known.store_id_resolved.eq(focus_store)]
    history = alerts[pd.to_datetime(alerts.as_of_week_start).le(end)]
    flags = history[history.store_id.isin(scope.store_id_resolved.unique())].copy()
    weeks = pd.date_range(known.week_start.min(), end, freq="7D")
    positions = {date: i for i, date in enumerate(weeks)}
    cases = []
    # A current alert takes priority. Otherwise start at the first warning
    # for the store/issue with the largest observed alert count.
    if not flags.empty:
        flags["current"] = flags.as_of_week_start.eq(str(end.date()))
        flags = flags.sort_values(["current", "observed"], ascending=False, kind="stable")
        cases = list(flags[["store_id", "issue_type_id"]].drop_duplicates().itertuples(index=False, name=None))

    # Include a current issue even when the detector is quiet, and support
    # stores without prior alerts. Avoid implying that a complaint is an alert.
    operational = scope[scope.is_operational.eq(True)]
    if not operational.empty:
        latest = operational[operational.week_start.eq(operational.week_start.max())]
        ranked = (latest.assign(priority=latest.severity.map({"critical": 3, "high": 2, "medium": 1, "low": 0}))
                  .groupby(["store_id_resolved", "issue_type_id"]).priority.agg(["max", "size"])
                  .sort_values(["max", "size"], ascending=False))
        if not ranked.empty and ranked.index[0] not in cases:
            cases.append(ranked.index[0])

    stories = []
    groups = {}
    for sid, issue in cases:
        region = stores.at[sid, "region"]
        group = (region, issue)
        if group not in groups:
            region_stores = stores[stores.region.eq(region)].sort_values("store_name")
            evidence = known[known.region.eq(region) & known.issue_type_id.eq(issue)]
            if evidence.empty:
                continue
            meta = evidence.iloc[0]
            key = len(groups)
            events = []
            relevant = history[history.store_id.isin(region_stores.index) & history.issue_type_id.eq(issue)]
            for flag in relevant.itertuples():
                date = pd.Timestamp(flag.as_of_week_start)
                if date in positions:
                    events.append(dict(store=str(flag.store_id), week=positions[date],
                                       expected=round(float(flag.expected), 2) if pd.notna(flag.expected) else None))
            groups[group] = dict(
                key=key, region=str(region), issue=str(meta.issue_type), owner=str(meta.owner_function),
                step=get_action_details(issue)["step"].replace("; ", " and ").rstrip(".") + ".",
                stores=[dict(id=str(i), name=str(s.store_name), city=str(s.city) if pd.notna(s.city) else "")
                        for i, s in region_stores.iterrows()],
                events=events,
                rows=[dict(store=str(r.store_id_resolved), week=positions[r.week_start], channel=str(r.channel),
                           severity=str(r.severity), feedback_id=str(r.feedback_id), text=str(r.text))
                      for r in evidence.itertuples()],
            )
        graph = groups[group]
        flagged = sorted(e["week"] for e in graph["events"] if e["store"] == str(sid))
        last = len(weeks) - 1
        start = last if not flagged or last in flagged else flagged[0]
        stories.append(dict(group=graph["key"], store=str(sid), start=start))
    if not stories:
        return None
    return dict(dates=[d.strftime("%d %b %Y") for d in weeks], stories=stories, groups=list(groups.values()))


def render_replay(data, alerts, week, region, focus_store=None):
    scoped = data if focus_store is None else data[data.store_id_resolved.eq(focus_store)]
    story = replay_data(data, alerts, week, focus_store)
    if story:
        payload = json.dumps(story, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
        st.iframe(template("replay").replace("__DATA__", payload), height="content",
                  alt="Zenvo weekly store and region replay")
        with st.expander("Compare weekly escalation rates"):
            render_rates(scoped, alerts, week, region)
    else:
        render_rates(scoped, alerts, week, region)
