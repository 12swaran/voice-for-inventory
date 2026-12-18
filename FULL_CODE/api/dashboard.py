"""JSON for the React dashboard's reading pages: Home, What to fix, Warnings, Find a store, Reports.

Every answer is computed from the active dataset's files for one week and one region, exactly like the old
Streamlit pages did. Nothing here writes files.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response

from voice import dashboard_data as dd
from voice.actions import get_action_details
from voice.backend import aggregate, problem_groups, summary
from voice.escalation import CHAIN_WIDE, brief_scope, is_escalated, is_serious, is_watch
from voice.ghost import weekly_actions
from voice.replay import replay_data
from voice.replay import series as rate_series
from voice.replay import template as replay_template
from voice.workflow import workflow_summary

router = APIRouter(prefix="/api")


# ----------------------------------------------------------------------------------------------------------------------
# One request's view of the data
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class View:
    m: pd.DataFrame
    alerts: pd.DataFrame
    tax: pd.DataFrame
    week: pd.Timestamp
    region: str
    scoped: pd.DataFrame
    cur: pd.DataFrame
    prev: pd.DataFrame
    causal: pd.DataFrame
    ff: pd.DataFrame
    art: Path

    @property
    def names(self) -> dict:
        return dict(zip(self.tax["issue_type_id"], self.tax["issue_type"]))


def ready() -> bool:
    return (dd.active_artifacts_dir() / "feedback_enriched.csv").is_file()


def base_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    art = dd.active_artifacts_dir()
    if not (art / "feedback_enriched.csv").is_file():
        raise HTTPException(409, "The dataset has not been processed on this computer yet.")
    m, alerts, tax = dd.load_artifacts(art)
    return dd.with_local_state(m), alerts, tax, art


def view(week: str | None, region: str | None) -> View:
    m, alerts, tax, art = base_data()
    weeks = sorted(m["week_start"].unique())
    try:
        w = pd.Timestamp(week) if week else pd.Timestamp(weeks[-1])
    except (ValueError, TypeError):
        raise HTTPException(422, f"{week} is not a date. Use a week like {pd.Timestamp(weeks[-1]):%Y-%m-%d}.") from None
    if w not in set(pd.to_datetime(weeks)):
        raise HTTPException(404, f"No data for the week of {week}.")
    region = region or dd.ALL_REGIONS
    valid = {dd.ALL_REGIONS, dd.CHAIN_WIDE_OPTION, *m["region"].dropna().unique()}
    if region not in valid:
        raise HTTPException(404, f"Unknown region {region}.")
    scoped = dd.scope_rows(m, region)
    causal = dd.causal_alerts_up_to(alerts, w)
    ff = causal[causal["as_of_week_start"].eq(w.strftime("%Y-%m-%d"))
                & causal["store_id"].isin(scoped["store_id_resolved"].dropna().unique())] if not causal.empty else causal
    return View(m, alerts, tax, w, region, scoped, scoped[scoped["week_start"].eq(w)],
                scoped[scoped["week_start"].eq(w - pd.Timedelta(days=7))], causal, ff, art)


def dates(week: pd.Timestamp) -> str:
    end = week + pd.Timedelta(days=6)
    return f"{week:%d %b} to {end:%d %b %Y}"


def step_for(issue_type_id, owner=None, severity=None) -> str:
    return get_action_details(issue_type_id, owner, severity)["step"]


def week_history(data: pd.DataFrame, week: pd.Timestamp, code: str, n: int = 6) -> list[dict]:
    """Mentions of one problem in each of the last n weeks. None means no data for that week."""
    weeks = pd.date_range(end=week, periods=n, freq="7D")
    counts = data.loc[data["is_operational"].astype(bool) & data["issue_type_id"].eq(code), "week_start"].value_counts()
    have = set(data["week_start"])
    return [{"week": d.strftime("%Y-%m-%d"), "label": f"{d:%d %b}", "count": int(counts.get(d, 0)) if d in have else None}
            for d in weeks]


def problems_json(top: pd.DataFrame, prev: pd.DataFrame | None = None) -> list[dict]:
    """The ranked list of problems, with plain words for urgency and change."""
    prev_counts = (prev[prev["is_operational"].astype(bool)]["issue_type_id"].value_counts()
                   if prev is not None and not prev.empty else None)
    out = []
    for rank, r in enumerate(top.itertuples(), 1):
        if prev is not None:
            before = None if prev_counts is None else int(prev_counts.get(r.issue_type_id, 0))
            change, direction = dd.change_words(int(r.complaints), before)
        else:
            change, direction = dd.trend_sentence(r.trend_pp)
        out.append({
            "rank": rank, "problem": str(r.issue_type), "problem_id": str(r.issue_type_id), "team": str(r.owner_function),
            "step": step_for(r.issue_type_id, r.owner_function, r.severity), "severity": str(r.severity),
            "urgency": dd.urgency_words(r.severity), "complaints": int(r.complaints), "stores": int(r.affected_stores or 0),
            "store_names": str(r.affected_store_names) if pd.notna(r.affected_store_names) and r.affected_store_names else "",
            "change": change, "direction": direction, "warnings": int(r.emerging_alerts or 0),
            "evidence_ids": [x for x in str(r.evidence_ids).split(";") if x],
        })
    return out


def warning_json(r: dict) -> dict:
    return {
        "key": f"{r['as_of_week_start']}|{r['store_id']}|{r['issue_type_id']}",
        "week": r["as_of_week_start"], "week_label": f"{pd.Timestamp(r['as_of_week_start']):%d %b %Y}",
        "store": str(r.get("store_name") or r["store_id"]), "store_id": str(r["store_id"]),
        "problem": str(r.get("issue_type") or r["issue_type_id"]), "problem_id": str(r["issue_type_id"]),
        "observed": int(round(float(r["observed"]))), "expected": round(float(r["expected"]), 1),
        "team": str(r.get("owner_function") or "Store Ops"), "step": step_for(r["issue_type_id"]),
        "region": dd._clean(r.get("region")), "first_detected": dd._clean(r.get("first_detected_week")),
        "evidence_count": len([x for x in str(r["evidence_feedback_ids"]).split(";") if x]),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Meta: what can be chosen at the top of every page
# ----------------------------------------------------------------------------------------------------------------------
@router.get("/meta")
def meta() -> dict:
    ds = dd.active_dataset()
    info = {"dataset": {"key": ds["dataset_key"], "name": ds["dataset_name"], "original": ds["dataset_key"] == "original",
                        "build_seconds": ds["build_seconds"],
                        "can_reset": (dd.ART / "feedback_enriched.csv").is_file()}, "ready": ready()}
    if not info["ready"]:
        from voice.datasets import REQUIRED_FILES, resolve_original_data_dir
        src = resolve_original_data_dir()
        info["first_run"] = {"original": Path(ds["artifacts_dir"]).resolve() == dd.ART.resolve(),
                             "data_folder": str(dd.BASE.parent / "data"),
                             "missing": [f for f in REQUIRED_FILES if not (src / f).is_file()]}
        return info
    m, alerts, _, _ = base_data()
    counts = alerts["as_of_week_start"].value_counts().to_dict() if not alerts.empty else {}
    weeks = sorted(m["week_start"].unique(), reverse=True)
    regions = [dd.ALL_REGIONS, *sorted(m["region"].dropna().unique())] + ([dd.CHAIN_WIDE_OPTION] if m["region"].isna().any() else [])
    ws = workflow_summary(db_path=dd.active_db_path())
    info.update(
        regions=[{"value": r, "label": dd.region_label(r)} for r in regions],
        weeks=[{"value": pd.Timestamp(w).strftime("%Y-%m-%d"), "label": dd.week_label(w),
                "warnings": int(counts.get(pd.Timestamp(w).strftime("%Y-%m-%d"), 0))} for w in weeks],
        corrections=int(ws["human_corrections"]),
    )
    return info


# ----------------------------------------------------------------------------------------------------------------------
# Home
# ----------------------------------------------------------------------------------------------------------------------
@router.get("/home")
def home(week: str | None = None, region: str | None = None) -> dict:
    v = view(week, region)
    cur, prev = v.cur, v.prev
    urgent = int(cur["severity"].eq("critical").sum())
    stores = int(cur[cur["is_operational"].astype(bool)]["store_id_resolved"].nunique())
    if urgent:
        status, tone = "Needs attention today", "red"
    elif len(v.ff):
        status, tone = "Keep an eye on it", "amber"
    else:
        status, tone = "All calm", "green"

    top = summary(v.scoped, v.week, flags=v.ff)
    if v.region == dd.CHAIN_WIDE_OPTION and not top.empty:
        top = top[top.actionable_count.gt(0)]

    now = cur[cur["is_operational"].astype(bool)]["issue_type_id"].value_counts()
    before = prev[prev["is_operational"].astype(bool)]["issue_type_id"].value_counts() if not prev.empty else pd.Series(dtype=int)
    change = now.sub(before, fill_value=0).sort_values(ascending=False)
    if prev.empty or change.empty or change.iloc[0] <= 0:
        biggest = {"text": "No problem grew compared with last week.", "problem": None, "more": 0}
    else:
        code, diff = change.index[0], int(change.iloc[0])
        biggest = {"text": f"{v.names.get(code, code)} went up the most: {dd.plural(diff, 'complaint')} more than last week.",
                   "problem": v.names.get(code, code), "more": diff}

    latest = cur[cur["severity"].eq("critical")].sort_values("created_at", ascending=False).head(4)
    ops = cur[cur["is_operational"].astype(bool)]
    by = "region" if v.region == dd.ALL_REGIONS else "store_name"
    where = ops[by].fillna("No store named" if by == "store_name" else "Online orders (no store)").value_counts().head(6)

    scope = ("Online orders and messages that name no store" if v.region == dd.CHAIN_WIDE_OPTION
             else "Every region" if v.region == dd.ALL_REGIONS else f"{v.region} region")
    first = top.iloc[0] if not top.empty else None
    return {
        "scope": scope, "dates": dates(v.week), "status": status, "tone": tone,
        "total": len(cur), "before": len(prev) if not prev.empty else None, "urgent": urgent, "warnings": len(v.ff),
        "stores": stores, "problems": problems_json(top.head(5), prev), "problem_count": len(top),
        "first": None if first is None else {"problem": str(first.issue_type), "history": week_history(v.scoped, v.week, first.issue_type_id)},
        "biggest_change": biggest,
        "latest_urgent": [{"id": r.feedback_id, "problem": str(r.issue_type), "text": str(r.text),
                           "store": str(r.store_name) if pd.notna(r.store_name) else "No store named",
                           "when": pd.Timestamp(r.created_at).isoformat()} for r in latest.itertuples()],
        "where": {"by": "region" if by == "region" else "store", "rows": [{"name": str(k), "count": int(n)} for k, n in where.items()]},
        "has_ghost": not v.ff.empty,
    }


# ----------------------------------------------------------------------------------------------------------------------
# What to fix: grouped problems
# ----------------------------------------------------------------------------------------------------------------------
@router.get("/fix")
def fix(week: str | None = None, region: str | None = None, team: str | None = None) -> dict:
    v = view(week, region)
    groups = problem_groups(v.cur, v.ff)
    teams = sorted(groups["owner_function"].dropna().unique()) if not groups.empty else []
    if team and not groups.empty:
        groups = groups[groups["owner_function"].eq(team)].reset_index(drop=True)
    items = []
    for i, g in enumerate(groups.itertuples(), 1):
        items.append({
            "rank": i, "problem": str(g.issue_type), "problem_id": str(g.issue_type_id),
            "store": str(g.store_name) if pd.notna(g.store_name) and g.store_name else None,
            "store_id": dd._clean(g.store_id), "region": dd._clean(g.region),
            "team": str(g.owner_function), "step": step_for(g.issue_type_id), "severity": str(g.severity),
            "urgency": dd.urgency_words(g.severity), "reports": int(g.reports), "escalated": bool(g.escalated),
            "first_seen": pd.Timestamp(g.first_seen).isoformat(),
            "channels": [dd.CHANNEL_LABELS.get(c, c) for c in str(g.channel_list).split(";") if c],
            "ids": [x for x in str(g.feedback_ids).split(";") if x],
        })
    return {
        "warnings": [warning_json(r) for r in v.ff.to_dict("records")],
        "teams": teams, "items": items,
        "counts": {"problems": len(groups), "fix_today": int(groups["severity"].eq("critical").sum()) if not groups.empty else 0,
                   "need_manager": int(groups["escalated"].sum()) if not groups.empty else 0},
        "has_ghost": not v.ff.empty,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Message lists: every complaint, needs checking, search, one store, evidence
# ----------------------------------------------------------------------------------------------------------------------
def _split(values: list[str] | None) -> list[str]:
    out = []
    for v in values or []:
        out += [x for x in str(v).split(",") if x]
    return out


def _day(text: str | None, what: str) -> str | None:
    if not text:
        return None
    try:
        return f"{pd.Timestamp(text):%Y-%m-%d}"
    except (ValueError, TypeError):
        raise HTTPException(422, f"The {what} date {text} is not a date.") from None


def filtered_messages(v: View, *, preset: str, when: str, start: str | None, end: str | None, q: str, store: str,
                      team: str, review: str, actionable: str, issue: list[str], severity: list[str], channel: list[str],
                      lang: list[str], ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows a message list shows, and the rows its filter options come from."""
    if ids:
        pool = v.m[v.m["feedback_id"].isin(ids)]
        return pool, pool
    pool = v.scoped if when != "week" else v.cur
    if preset == "complaints":
        pool = pool[pool["actionable"].eq(1) | is_serious(pool)]
    s = e = None
    if when == "range":
        s, e = _day(start, "From"), _day(end, "To")
        if s and e and s > e:
            raise HTTPException(422, "The From date is after the To date.")
    rows = dd.apply_feedback_filters(
        pool, start_date=s, end_date=e, store_filter=store or "All stores", issue_filter=issue or None,
        severity_filter=severity or None, actionability_filter=actionable or "All", channel_filter=channel or None,
        lang_filter=lang or None, review_filter=review or ("any" if preset == "review" else "all"),
        department_filter=team or "All", search_query=q)
    return rows, pool


@router.get("/messages")
def messages(week: str | None = None, region: str | None = None, preset: str = Query("all", pattern="^(all|complaints|review)$"),
             when: str = Query("week", pattern="^(week|all|range)$"), start: str | None = None, end: str | None = None,
             q: str = "", store: str = "", team: str = "", review: str = "", actionable: str = "",
             issue: list[str] | None = Query(None), severity: list[str] | None = Query(None),
             channel: list[str] | None = Query(None), lang: list[str] | None = Query(None), ids: str = "",
             page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=100)) -> dict:
    v = view(week, region)
    rows, pool = filtered_messages(v, preset=preset, when=when, start=start, end=end, q=q, store=store, team=team,
                                   review=review, actionable=actionable, issue=_split(issue), severity=_split(severity),
                                   channel=_split(channel), lang=_split(lang), ids=_split([ids]))
    rows = dd.sort_most_urgent(rows)
    pages = max(1, (len(rows) + page_size - 1) // page_size)
    page = min(page, pages)
    shown = rows.iloc[(page - 1) * page_size: page * page_size]
    counts = {"total": len(rows)}
    if preset == "complaints":
        counts.update(need_manager=int(is_escalated(rows).sum()), serious_unclear=int(is_watch(rows).sum()))
    if preset == "review":
        counts.update(unsure_problem=int(rows["needs_review"].eq(1).sum()), unsure_store=int(rows["is_uncertain_store"].sum()))
        serious = rows[rows["is_serious_multilingual"]]
        counts["not_english"] = [{"language": dd.LANG_NAMES.get(k, k), "count": int(n)} for k, n in serious["lang"].value_counts().items()]
    opts_src = pool
    span = (v.m["created_at"].min(), v.m["created_at"].max())
    return {
        "total": len(rows), "page": page, "pages": pages, "page_size": page_size, "counts": counts,
        "items": dd.messages_json(shown),
        "options": {
            "stores": [{"value": s, "label": s} for s in sorted(opts_src["store_name"].dropna().unique())]
                      + ([{"value": "Unresolved / Unknown store", "label": "No store named"}] if opts_src["store_id_resolved"].isna().any() else []),
            "teams": sorted(opts_src["owner_function"].dropna().unique()),
            "problems": sorted(opts_src["issue_type"].dropna().unique()),
            "severities": [{"value": s, "label": dd.urgency_words(s)} for s in dd.SEVERITY_ORDER if s in set(opts_src["severity"])],
            "channels": [{"value": c, "label": dd.CHANNEL_LABELS.get(c, c)} for c in sorted(opts_src["channel"].dropna().unique())],
            "languages": [{"value": c, "label": dd.LANG_NAMES.get(c, c)} for c in sorted(opts_src["lang"].dropna().unique())],
            "reviews": [{"value": k, "label": t} for k, t in dd.REVIEW_FILTERS.items()],
            "first_day": pd.Timestamp(span[0]).strftime("%Y-%m-%d"), "last_day": pd.Timestamp(span[1]).strftime("%Y-%m-%d"),
        },
    }


def safe_csv(df: pd.DataFrame) -> str:
    """CSV text in which no cell can run as a spreadsheet formula (=, +, -, @, tab or CR at the start)."""
    risky = ("=", "+", "-", "@", "\t", "\r")

    def plain(x):
        return "'" + x if isinstance(x, str) and x.startswith(risky) else x
    text = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    return df.assign(**{c: df[c].map(plain) for c in text}).to_csv(index=False)


@router.get("/messages.csv")
def messages_csv(week: str | None = None, region: str | None = None, preset: str = "all", when: str = "week",
                 start: str | None = None, end: str | None = None, q: str = "", store: str = "", team: str = "",
                 review: str = "", actionable: str = "", issue: list[str] | None = Query(None),
                 severity: list[str] | None = Query(None), channel: list[str] | None = Query(None),
                 lang: list[str] | None = Query(None), ids: str = "") -> Response:
    v = view(week, region)
    rows, _ = filtered_messages(v, preset=preset, when=when, start=start, end=end, q=q, store=store, team=team,
                                review=review, actionable=actionable, issue=_split(issue), severity=_split(severity),
                                channel=_split(channel), lang=_split(lang), ids=_split([ids]))
    return Response(safe_csv(dd.sort_most_urgent(rows)), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="messages.csv"'})


# ----------------------------------------------------------------------------------------------------------------------
# Warnings
# ----------------------------------------------------------------------------------------------------------------------
def detector_math(trace: pd.DataFrame, store_id: str, issue_type_id: str, week_str: str) -> dict | None:
    """The detector's own numbers for one warning, for the technical details."""
    if trace.empty:
        return None
    t = trace[trace["store_id"].eq(store_id) & trace["issue_type_id"].eq(issue_type_id) & trace["week_start"].eq(week_str)]
    if t.empty:
        return None
    d = t.iloc[0]
    sig = [("Gradual rise over several weeks", d["ewma"], d["ewma_threshold"]),
           ("Small extra amounts adding up", d["cusum"], d["cusum_threshold"]),
           ("Sudden jump this week", d["spike"], d["spike_threshold"])]
    return {
        "history_complaints": int(d["history_complaints"]), "history_feedback": int(d["history_feedback"]),
        "store_feedback": int(d["store_feedback"]), "observed": int(d["observed"]),
        "expected_store_only": round(float(d["expected_store_only"]), 2), "chain_factor": round(float(d["chain_factor"]), 2),
        "region_factor": round(float(d["region_factor"]), 2), "expected": round(float(d["expected"]), 2),
        "signals": [{"name": n, "value": round(float(val), 2), "alarm_at": round(float(th), 2), "alarm": bool(val >= th)} for n, val, th in sig],
        "score": round(float(d["score"]), 2), "rank": dd._clean(d["rank_in_week"]), "channels": int(d["channels"]),
        "decision": str(d["decision_reason"]),
    }


@router.get("/warnings")
def warnings(week: str | None = None, region: str | None = None) -> dict:
    v = view(week, region)
    trace = dd.load_trace(v.art)
    week_str = v.week.strftime("%Y-%m-%d")
    current = []
    for r in v.ff.to_dict("records"):
        current.append({**warning_json(r), "math": detector_math(trace, r["store_id"], r["issue_type_id"], week_str)})
    near = dd.held_back_alarms(trace, v.scoped, v.week)
    scoped_ids = set(v.scoped["store_id_resolved"].dropna().unique())
    history = v.causal[v.causal["store_id"].isin(scoped_ids)] if not v.causal.empty else v.causal
    return {
        "week_label": f"{v.week:%d %b %Y}", "current": current,
        "held_back": [{"store": str(r.store_name), "problem": v.names.get(r.issue_type_id, r.issue_type_id),
                       "observed": int(r.observed), "expected": round(float(r.expected), 1), "why": str(r.decision_reason)}
                      for r in near.itertuples()],
        "history": [warning_json(r) for r in history.sort_values("as_of_week_start", ascending=False).to_dict("records")],
        "has_trace": not trace.empty,
    }


@router.get("/warnings/detail")
def warning_detail(key: str, week: str | None = None, region: str | None = None) -> dict:
    v = view(week, region)
    try:
        as_of, store_id, issue_id = key.split("|")
    except ValueError as e:
        raise HTTPException(422, "key must be week|store|problem") from e
    hit = v.alerts[v.alerts["as_of_week_start"].eq(as_of) & v.alerts["store_id"].eq(store_id) & v.alerts["issue_type_id"].eq(issue_id)]
    if hit.empty or pd.Timestamp(as_of) > v.week:
        raise HTTPException(404, "No such warning up to this week.")
    a = hit.iloc[0].to_dict()
    as_of_dt = pd.Timestamp(as_of)
    s = dd.causal_alert_history(v.m, store_id, issue_id, as_of)
    trace = dd.load_trace(v.art)
    tr = trace[trace["store_id"].eq(store_id) & trace["issue_type_id"].eq(issue_id) & trace["week_start"].le(as_of)] if not trace.empty else trace
    expected = dict(zip(pd.to_datetime(tr["week_start"]), tr["expected"])) if not tr.empty else {}
    ids = [x for x in str(a["evidence_feedback_ids"]).split(";") if x]
    ev = v.m[v.m["feedback_id"].isin(ids) & (v.m["week_start"] <= as_of_dt)]
    return {
        "warning": warning_json(a), "known_on": f"{as_of_dt + pd.Timedelta(days=6):%d %b %Y}",
        "series": [{"week": r.week_start.strftime("%Y-%m-%d"), "label": f"{r.week_start:%d %b}", "complaints": int(r.complaints),
                    "messages": int(r.store_feedback), "expected": dd._clean(round(float(expected[r.week_start]), 2)) if r.week_start in expected else None,
                    "is_warning_week": r.week_start == as_of_dt} for r in s.itertuples()],
        "flat_expected": None if expected else round(float(a["expected"]), 2),
        "evidence": dd.messages_json(dd.sort_most_urgent(ev)), "evidence_total": len(ids),
    }


def _html_page(name: str, marker: str, payload) -> HTMLResponse:
    import json
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return HTMLResponse(replay_template(name).replace(marker, data))


@router.get("/replay.html", response_class=HTMLResponse)
def replay_page(week: str | None = None, region: str | None = None, store: str | None = None) -> HTMLResponse:
    """The week-by-week replay drawing, shown in a frame on the Warnings and Find a store pages."""
    v = view(week, region)
    data = v.m[v.m["region"].eq(v.scoped.loc[v.scoped["store_id_resolved"].eq(store), "region"].iloc[0])] if store and v.scoped["store_id_resolved"].eq(store).any() else v.scoped
    story = replay_data(data, v.causal, v.week, store)
    if story:
        return _html_page("replay", "__DATA__", story)
    rows = v.scoped if not store else v.scoped[v.scoped["store_id_resolved"].eq(store)]
    return _html_page("rates", "__TRACKS__", rate_series(rows, v.causal, v.week, v.region) or [])


@router.get("/rates.html", response_class=HTMLResponse)
def rates_page(week: str | None = None, region: str | None = None, store: str | None = None) -> HTMLResponse:
    v = view(week, region)
    rows = v.scoped if not store else v.scoped[v.scoped["store_id_resolved"].eq(store)]
    return _html_page("rates", "__TRACKS__", rate_series(rows, v.causal, v.week, v.region) or [])


# ----------------------------------------------------------------------------------------------------------------------
# Find a store
# ----------------------------------------------------------------------------------------------------------------------
@router.get("/stores")
def stores(week: str | None = None, region: str | None = None) -> dict:
    v = view(week, region)
    s = v.scoped[["store_id_resolved", "store_name", "city", "region"]].dropna(subset=["store_id_resolved"]).drop_duplicates("store_id_resolved").sort_values("store_name")
    warned = set(v.causal["store_id"].unique()) if not v.causal.empty else set()
    week_counts = v.cur["store_id_resolved"].value_counts()
    serious = v.cur[v.cur["severity"].isin(["high", "critical"])]["store_id_resolved"].value_counts()
    return {"stores": [{"id": r.store_id_resolved, "name": str(r.store_name), "city": dd._clean(r.city), "region": dd._clean(r.region),
                        "had_warning": r.store_id_resolved in warned, "messages": int(week_counts.get(r.store_id_resolved, 0)),
                        "serious": int(serious.get(r.store_id_resolved, 0))} for r in s.itertuples()]}


@router.get("/store")
def store(id: str, week: str | None = None, region: str | None = None) -> dict:
    v = view(week, region)
    sm = v.scoped[v.scoped["store_id_resolved"].eq(id) & v.scoped["week_start"].le(v.week)]
    if sm.empty:
        raise HTTPException(404, "This store has no messages up to this week in this region.")
    s = sm.iloc[0]
    sw = sm[sm["week_start"].eq(v.week)]
    alerts = v.causal[v.causal["store_id"].eq(id)] if not v.causal.empty else v.causal
    facts = [str(x) for x in (s.get("city"), s.get("region"), s.get("format")) if pd.notna(x)]
    if pd.notna(s.get("size_sqft")):
        facts.append(f"{s['size_sqft']:,.0f} sq ft")
    if pd.notna(s.get("avg_weekly_footfall")):
        facts.append(f"about {s['avg_weekly_footfall']:,.0f} visitors a week")
    top = summary(sm, v.week, flags=alerts)
    reg = v.m[v.m["week_start"].le(v.week)]
    if pd.notna(s["region"]):
        reg = reg[reg["region"].eq(s["region"])]
    mine = sm.groupby("week_start")["is_operational"].mean().mul(100)
    theirs = reg.groupby("week_start")["is_operational"].mean().mul(100)
    return {
        "id": id, "name": str(s["store_name"]), "region": dd._clean(s["region"]), "facts": facts,
        "kpis": {"messages": len(sw), "serious": int(sw["severity"].isin(["high", "critical"]).sum()),
                 "complaint_share": round(float(100 * sw["is_operational"].mean()), 0) if len(sw) else 0,
                 "warnings": len(alerts),
                 "first_warning": f"{pd.Timestamp(alerts['first_detected_week'].min()):%d %b %Y}" if not alerts.empty else None},
        "problems": problems_json(top),
        "comparison": [{"week": w.strftime("%Y-%m-%d"), "label": f"{w:%d %b}", "store": round(float(mine.get(w, np.nan)), 1) if w in mine.index else None,
                        "region": round(float(theirs[w]), 1)} for w in theirs.index],
        "region_label": f"{s['region']} average" if pd.notna(s["region"]) else "Average",
    }


# ----------------------------------------------------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------------------------------------------------
def _brief_scope(v: View, scope: str | None) -> tuple[str, list[str]]:
    choices = sorted(brief_scope(v.m).unique(), key=lambda x: (x == CHAIN_WIDE, x))
    if v.region == dd.CHAIN_WIDE_OPTION:
        return CHAIN_WIDE, [CHAIN_WIDE]
    if v.region != dd.ALL_REGIONS:
        return v.region, [v.region]
    return (scope if scope in choices else choices[0]), choices


REPORT_FILES = (("brief_pdf", "Report (PDF)", "{w}_{s}.pdf"), ("brief_html", "Report (web page)", "{w}_{s}.html"),
                ("appendix_pdf", "Every case (PDF)", "appendix/{w}_{s}_appendix.pdf"),
                ("appendix_html", "Every case (web page)", "appendix/{w}_{s}_appendix.html"))


@router.get("/reports")
def reports(week: str | None = None, region: str | None = None, scope: str | None = None) -> dict:
    v = view(week, region)
    chosen, choices = _brief_scope(v, scope)
    scoped = v.m[brief_scope(v.m).eq(chosen)]
    cur = scoped[scoped["week_start"].eq(v.week)]
    prev = scoped[scoped["week_start"].eq(v.week - pd.Timedelta(days=7))]
    ff = v.ff[v.ff["store_id"].isin(scoped["store_id_resolved"].dropna())] if not v.ff.empty else v.ff
    top = summary(scoped, v.week, flags=ff)
    if chosen == CHAIN_WIDE and not top.empty:
        top = top[top.actionable_count.gt(0)]
    folder = v.art / "reports"
    w = v.week.strftime("%Y-%m-%d")
    evidence = cur.set_index("feedback_id")
    ranked = []
    for p in problems_json(top.head(5)):
        fid = p["evidence_ids"][0] if p["evidence_ids"] else None
        if fid in evidence.index:
            q = evidence.loc[fid]
            p["quote"] = {"text": str(q["text"]), "store": str(q["store_name"]) if pd.notna(q["store_name"]) else "No store named",
                          "when": pd.Timestamp(q["created_at"]).isoformat(), "id": fid}
        ranked.append(p)
    first = top.iloc[0] if not top.empty else None
    problems = problems_json(top, prev)
    return {
        "week": w, "actions": weekly_actions(cur, prev, ff, problems),
        "scope": chosen, "scope_label": dd.brief_label(chosen),
        "choices": [{"value": c, "label": dd.brief_label(c)} for c in choices],
        "summary": f"{dd.plural(len(cur), 'message')}, {int(is_escalated(cur).sum()):,} need a manager.",
        "first": None if first is None else {**problems_json(top.head(1))[0], "history": week_history(scoped, v.week, first.issue_type_id),
                                             "incidents": int(cur.loc[cur["issue_type_id"].eq(first.issue_type_id), "incident_id"].nunique())},
        "ranked": ranked, "all_problems": problems,
        "urgent": int(cur["severity"].eq("critical").sum()),
        "files": [{"kind": k, "label": label, "available": (folder / pattern.format(w=w, s=chosen)).is_file()} for k, label, pattern in REPORT_FILES],
        "zip": any(folder.glob(f"{w}_*.pdf")),
        "metrics": metrics(cur, ff, prev),
        "weekly": [{"week": d.strftime("%Y-%m-%d"), "label": f"{d:%d %b}", "messages": int(n), "actionable": int(a)}
                   for d, n, a in scoped[scoped["week_start"].le(v.week)].groupby("week_start")
                   .agg(n=("feedback_id", "size"), a=("actionable", "sum")).itertuples()],
        "teams": team_load(cur),
    }


def team_load(cur: pd.DataFrame) -> list[dict]:
    act = cur[cur["actionable"].eq(1) | cur["severity"].isin(["high", "critical"])]
    t = act.groupby(["owner_function", "severity"]).size().unstack(fill_value=0)
    out = [{"team": str(team), **{s: int(row.get(s, 0)) for s in dd.SEVERITY_ORDER}} for team, row in t.iterrows()]
    return sorted(out, key=lambda r: -sum(r[s] for s in dd.SEVERITY_ORDER))


def metrics(cur: pd.DataFrame, ff: pd.DataFrame, prev: pd.DataFrame | None) -> list[dict]:
    def stats(d):
        return [len(d), int(d["actionable"].sum()), int(d["severity"].eq("critical").sum()), int(d["severity"].eq("high").sum()),
                int(d[d["is_operational"].astype(bool)]["store_id_resolved"].nunique())]
    now = stats(cur)
    before = stats(prev) if prev is not None and not prev.empty else None
    labels = [("Messages", "Everything customers and staff wrote this week."),
              ("Clear action to take", "Specific problems that a team can act on."),
              ("Fix today", "Someone could get hurt or sick. Every one needs a person to look at it."),
              ("Fix within a day", "Serious by company rule or by what happened."),
              ("Stores with complaints", "Stores with at least one complaint this week.")]
    out = [{"label": l, "help": h, "value": now[i], "change": (now[i] - before[i]) if before else None} for i, (l, h) in enumerate(labels)]
    out.insert(4, {"label": "Warnings", "help": "Stores where one problem is suddenly growing fast.", "value": len(ff), "change": None})
    return out


@router.get("/reports/file")
def report_file(kind: str, week: str | None = None, region: str | None = None, scope: str | None = None):
    v = view(week, region)
    chosen, _ = _brief_scope(v, scope)
    pattern = {k: p for k, _, p in REPORT_FILES}.get(kind)
    if not pattern:
        raise HTTPException(404, "Unknown file.")
    path = v.art / "reports" / pattern.format(w=v.week.strftime("%Y-%m-%d"), s=chosen)
    if not path.is_file():
        raise HTTPException(404, "This file was not made for this dataset.")
    if kind.endswith("_html") and kind == "brief_html":
        return HTMLResponse(path.read_text(encoding="utf-8"))
    return FileResponse(path, filename=path.name)


@router.get("/reports/zip")
def report_zip(week: str | None = None, region: str | None = None) -> Response:
    v = view(week, region)
    w = v.week.strftime("%Y-%m-%d")
    folder = v.art / "reports"
    files = sorted(folder.glob(f"{w}_*.pdf")) + sorted((folder / "appendix").glob(f"{w}_*.pdf"))
    if not files:
        raise HTTPException(404, "No reports were made for this week.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, str(f.relative_to(folder)))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="weekly_reports_{w}.zip"'})


@router.get("/compare")
def compare(week: str | None = None, region: str | None = None) -> dict:
    v = view(week, region)
    weekly = (v.scoped[v.scoped["week_start"].le(v.week)].groupby("week_start")
              .agg(n=("feedback_id", "size"), a=("actionable", "sum"), s=("severity", lambda x: int(x.isin(["high", "critical"]).sum()))))
    no_store = dd.region_label(dd.CHAIN_WIDE_OPTION)
    sev = v.cur.assign(region=v.cur["region"].fillna(no_store)).groupby(["region", "severity"]).size().unstack(fill_value=0)
    regions = []
    if v.region == dd.ALL_REGIONS:
        agg = aggregate(v.cur.dropna(subset=["region"]), ["region"])
        warn = v.ff["region"].value_counts().to_dict() if not v.ff.empty else {}
        for r in agg.sort_values("high_or_critical", ascending=False).itertuples():
            regions.append({"region": str(r.region), "messages": int(r.total_feedback), "complaints": int(r.operational_complaints),
                            "share": round(float(r.complaint_rate_pct)), "serious": int(r.high_or_critical), "warnings": int(warn.get(r.region, 0))})
    order = sorted([r for r in sev.index if r != no_store]) + ([no_store] if no_store in sev.index else [])
    return {
        "metrics": metrics(v.cur, v.ff, v.prev),
        "trend": [{"week": d.strftime("%Y-%m-%d"), "label": f"{d:%d %b}", "messages": int(n), "actionable": int(a), "serious": int(s),
                   "selected": d == v.week} for d, n, a, s in weekly.itertuples()],
        "by_region": [{"region": r, **{s: int(sev.loc[r].get(s, 0)) for s in dd.SEVERITY_ORDER}} for r in order],
        "unknown": int(v.cur["region"].isna().sum()), "total": len(v.cur), "regions": regions,
    }
