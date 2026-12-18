"""The lookups Ask Zenvo's AI can call, written once for every AI service.

Design rules:
- Read-only. No tool changes, saves or sends anything.
- One set of filter names (region, store, problem, team, urgency, channel, language, needs_check, words) and one
  way to choose time (week, or period plus dates), so the model learns them once.
- Never past the week chosen on the dashboard: the dashboard is "as of" that week, and so is every answer.
- Small JSON results: counts, short lists and message summaries, capped, never whole tables.
- A wrong input gives an error that lists the valid choices, so the model can correct itself.
- Every message a tool looks at is remembered, so the page can show the evidence under the answer.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from voice.actions import get_action_details
from voice.kit import urgency_words

ALL_REGIONS = "All regions"
NO_STORE = "Chain-wide (no store)"
SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
CHANNELS = {"in_app": "In-app rating", "online_review": "Online review", "call_centre_ticket": "Call-centre ticket",
            "staff_shift_note": "Staff shift note"}
LANGUAGES = {"en": "English", "hi": "Hinglish", "ta": "Tamil", "mr": "Marathi"}
MAX_RESULT_CHARS = 12000


@dataclass
class AskContext:
    """The data and the dashboard choices the assistant answers from."""
    m: pd.DataFrame                      # every message, one row each (feedback_enriched + local corrections)
    alerts: pd.DataFrame                 # every warning the detector raised
    week: pd.Timestamp                   # the week chosen at the top of the dashboard
    region: str = ALL_REGIONS            # the region chosen at the top of the dashboard
    data_id: str = ""                    # changes when the data changes; keys the saved answers
    evidence: list[str] = field(default_factory=list)


# ==============================================================================
# Shared helpers: time, place, filters
# ==============================================================================
def _weeks(ctx: AskContext) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(ctx.m["week_start"].unique()))


def _week_words(week: pd.Timestamp) -> str:
    return f"{week:%d %b} to {week + pd.Timedelta(days=6):%d %b %Y}"


def _limit_day(ctx: AskContext) -> pd.Timestamp:
    """The last moment the dashboard shows: the end of its chosen week."""
    return pd.Timestamp(ctx.week) + pd.Timedelta(days=7)


def _pick_week(ctx: AskContext, week: str = "") -> pd.Timestamp:
    """The reporting week that contains the date; the dashboard's week when none is given."""
    if not str(week or "").strip():
        return pd.Timestamp(ctx.week)
    try:
        day = pd.Timestamp(str(week).strip())
    except (ValueError, TypeError):
        raise ValueError(f"'{week}' is not a date. Use YYYY-MM-DD.") from None
    if day >= _limit_day(ctx):
        raise ValueError(f"The dashboard is set to the week of {_week_words(pd.Timestamp(ctx.week))}, so later weeks "
                         "are hidden. Tell the user to change 'Which week?' at the top to see them.")
    weeks = _weeks(ctx)
    earlier = [w for w in weeks if w <= day]
    if not earlier:
        raise ValueError(f"There is no data before {weeks[0]:%d %b %Y}.")
    return earlier[-1]


def _region(ctx: AskContext, region: str = "") -> tuple[pd.DataFrame, str]:
    """Messages for a region. Empty means the region chosen on the dashboard."""
    region = str(region or "").strip() or ctx.region
    low = region.lower()
    if low in ("all", "all regions", "every region", "everywhere", "chain", "whole chain"):
        return ctx.m, ALL_REGIONS
    if low.startswith("online") or low in ("no store", NO_STORE.lower()):
        return ctx.m[ctx.m["region"].isna()], "Online orders (no store)"
    known = {r.lower(): r for r in ctx.m["region"].dropna().unique()}
    if low not in known:
        raise ValueError(f"Unknown region '{region}'. Use one of: {', '.join(sorted(known.values()))}, all, online.")
    return ctx.m[ctx.m["region"].eq(known[low])], known[low]


def _period(ctx: AskContext, df: pd.DataFrame, period: str = "week", week: str = "", date_from: str = "",
            date_to: str = "") -> tuple[pd.DataFrame, str]:
    """Messages in a time window that never goes past the dashboard's week."""
    period = (period or "week").strip().lower()
    end = _limit_day(ctx)
    if period == "week":
        wk = _pick_week(ctx, week)
        return df[df["week_start"].eq(wk)], f"week of {_week_words(wk)}"
    if period in ("last_4_weeks", "last_12_weeks"):
        wk = _pick_week(ctx, week)
        n = 4 if period == "last_4_weeks" else 12
        start = wk - pd.Timedelta(weeks=n - 1)
        return df[(df["week_start"] >= start) & (df["week_start"] <= wk)], f"{n} weeks from {start:%d %b} to {wk + pd.Timedelta(days=6):%d %b %Y}"
    if period == "all":
        return df[df["created_at"] < end], f"every week up to {end - pd.Timedelta(days=1):%d %b %Y}"
    if period == "dates":
        try:
            lo = pd.Timestamp(date_from) if date_from else pd.Timestamp(df["created_at"].min()).normalize()
            hi = (pd.Timestamp(date_to) + pd.Timedelta(days=1)) if date_to else end
        except (ValueError, TypeError):
            raise ValueError("date_from and date_to must be dates like 2026-09-21.") from None
        hi = min(hi, end)
        return df[(df["created_at"] >= lo) & (df["created_at"] < hi)], f"{lo:%d %b %Y} to {hi - pd.Timedelta(days=1):%d %b %Y}"
    raise ValueError("period must be one of: week, last_4_weeks, last_12_weeks, all, dates.")


def _stores(ctx: AskContext) -> pd.DataFrame:
    cols = ["store_id_resolved", "store_name", "locality", "city", "region", "format"]
    return ctx.m[cols].dropna(subset=["store_id_resolved"]).drop_duplicates("store_id_resolved")


def _pick_store(ctx: AskContext, store: str) -> pd.Series:
    """A store from its ID, name, area or a close spelling of them."""
    from rapidfuzz import fuzz, process, utils

    stores = _stores(ctx)
    text = str(store).strip()
    exact = stores[stores["store_id_resolved"].str.upper().eq(text.upper())]
    if not exact.empty:
        return exact.iloc[0]
    labels = {i: f"{r.store_name} {r.locality} {r.city}" for i, r in stores.iterrows()}
    best = process.extractOne(text, labels, scorer=fuzz.WRatio, processor=utils.default_process, score_cutoff=80)
    if best is None:
        raise ValueError(f"No store matches '{store}'. Call find_stores to look it up.")
    return stores.loc[best[2]]


def _pick_issue(ctx: AskContext, issue: str) -> str:
    text = str(issue).strip()
    names = ctx.m.drop_duplicates("issue_type_id").set_index("issue_type_id")["issue_type"]
    if text.upper() in names.index:
        return text.upper()
    hit = names[names.str.lower().str.contains(text.lower(), regex=False)]
    if not hit.empty:
        return str(hit.index[0])
    raise ValueError(f"Unknown problem type '{issue}'. Use an ID like IT06 from the problem list.")


def _pick_code(value: str, names: dict, what: str) -> str:
    low = str(value).strip().lower()
    for code, name in names.items():
        if low in (code.lower(), name.lower()):
            return code
    raise ValueError(f"Unknown {what} '{value}'. Use one of: {', '.join(names.values())}.")


def _filter(ctx: AskContext, df: pd.DataFrame, *, store: str = "", problem: str = "", team: str = "",
            urgency: str = "", channel: str = "", language: str = "", needs_check: bool = False,
            words: str = "", complaints_only: bool = False) -> pd.DataFrame:
    """The shared filters. Every one is optional."""
    if store:
        df = df[df["store_id_resolved"].eq(_pick_store(ctx, store)["store_id_resolved"])]
    if problem:
        df = df[df["issue_type_id"].eq(_pick_issue(ctx, problem))]
    if team:
        teams = {t.lower(): t for t in ctx.m["owner_function"].dropna().unique()}
        if team.strip().lower() not in teams:
            raise ValueError(f"Unknown team '{team}'. Use one of: {', '.join(sorted(teams.values()))}.")
        df = df[df["owner_function"].eq(teams[team.strip().lower()])]
    if urgency:
        u = urgency.strip().lower()
        words_to_code = {urgency_words(k).lower(): k for k in SEVERITY_RANK}
        u = words_to_code.get(u, u)
        if u not in SEVERITY_RANK:
            raise ValueError("urgency must be critical, high, medium or low.")
        df = df[df["severity"].eq(u)]
    if channel:
        df = df[df["channel"].eq(_pick_code(channel, CHANNELS, "channel"))]
    if language:
        df = df[df["lang"].eq(_pick_code(language, LANGUAGES, "language"))]
    if needs_check:
        df = df[df["needs_any_review"].astype(bool)]
    if str(words).strip():
        df = df[df["text"].str.contains(str(words).strip(), case=False, regex=False, na=False)]
    if complaints_only:
        df = df[df["is_operational"].astype(bool)]
    return df


def _complaints(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["is_operational"].astype(bool)]


def _worst(values) -> str:
    return min(values, key=lambda v: SEVERITY_RANK.get(v, 9))


def _remember(ctx: AskContext, ids) -> None:
    for fid in ids:
        if fid not in ctx.evidence:
            ctx.evidence.append(str(fid))


def _most_urgent_first(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["severity", "created_at"], ascending=[True, False],
                          key=lambda s: s.map(SEVERITY_RANK) if s.name == "severity" else s)


def _message_json(r) -> dict:
    return {
        "id": r.feedback_id, "date": f"{pd.Timestamp(r.created_at):%d %b %Y %H:%M}",
        "store": r.store_name if pd.notna(r.store_name) else "no store named",
        "problem": r.issue_type, "urgency": urgency_words(r.severity), "team": r.owner_function,
        "from": CHANNELS.get(r.channel, r.channel), "language": LANGUAGES.get(r.lang, r.lang),
        "rating": None if pd.isna(r.rating) else int(r.rating),
        "needs_person_to_check": str(r.uncertainty_reasons) if str(r.uncertainty_reasons) != "None" else None,
        "text": str(r.text)[:400],
    }


def _action(issue_type_id: str) -> dict:
    a = get_action_details(issue_type_id)
    return {"first_step": a["step"], "check_afterwards": a["verification"], "deadline": a["sla"]}


# ==============================================================================
# The lookups
# ==============================================================================
def overview(ctx: AskContext, region: str = "", week: str = "") -> dict:
    df, region_name = _region(ctx, region)
    wk = _pick_week(ctx, week)
    cur, prev = df[df["week_start"].eq(wk)], df[df["week_start"].eq(wk - pd.Timedelta(days=7))]
    comp, before = _complaints(cur), _complaints(prev)["issue_type_id"].value_counts()
    top = (comp.groupby(["issue_type_id", "issue_type", "owner_function"])
           .agg(complaints=("feedback_id", "size"), stores=("store_id_resolved", "nunique"), worst=("severity", _worst))
           .reset_index())
    top = top.assign(rank=top["worst"].map(SEVERITY_RANK)).sort_values(["rank", "complaints"], ascending=[True, False]).head(8)
    alerts = ctx.alerts[ctx.alerts["as_of_week_start"].eq(f"{wk:%Y-%m-%d}")]
    if region_name != ALL_REGIONS:
        alerts = alerts[alerts["store_id"].isin(df["store_id_resolved"].dropna().unique())]
    return {
        "region": region_name, "week": _week_words(wk),
        "messages": len(cur), "messages_last_week": len(prev) if not prev.empty else None,
        "complaints": len(comp), "fix_today": int(cur["severity"].eq("critical").sum()),
        "fix_within_a_day": int(cur["severity"].eq("high").sum()),
        "need_a_person_to_check": int(cur["needs_any_review"].astype(bool).sum()),
        "stores_with_complaints": int(comp["store_id_resolved"].nunique()),
        "warnings_this_week": len(alerts),
        "top_problems": [{
            "problem_id": r.issue_type_id, "problem": r.issue_type, "worst_urgency": urgency_words(r.worst),
            "complaints": int(r.complaints), "complaints_last_week": int(before.get(r.issue_type_id, 0)),
            "stores": int(r.stores), "team": r.owner_function, "first_step": get_action_details(r.issue_type_id)["step"],
        } for r in top.itertuples()],
        "messages_by_region": cur["region"].fillna("Online orders (no store)").value_counts().to_dict(),
    }


def problems_to_fix(ctx: AskContext, region: str = "", week: str = "", store: str = "", problem: str = "",
                    team: str = "", urgency: str = "", limit: int = 10) -> dict:
    df, region_name = _region(ctx, region)
    wk = _pick_week(ctx, week)
    cur = _filter(ctx, df[df["week_start"].eq(wk)], store=store, problem=problem, team=team, urgency=urgency,
                  complaints_only=True)
    groups = (cur.assign(store=cur["store_name"].fillna("no store named"))
              .groupby(["store", "issue_type_id", "issue_type", "owner_function"])
              .agg(messages=("feedback_id", "size"), worst=("severity", _worst), ids=("feedback_id", list))
              .reset_index())
    groups = groups.assign(rank=groups["worst"].map(SEVERITY_RANK)).sort_values(["rank", "messages"], ascending=[True, False])
    shown = groups.head(max(1, min(int(limit), 25)))
    _remember(ctx, [i for ids in shown["ids"] for i in ids][:30])
    return {
        "region": region_name, "week": _week_words(wk), "total_problems": len(groups),
        "problems": [{
            "store": r.store, "problem_id": r.issue_type_id, "problem": r.issue_type, "urgency": urgency_words(r.worst),
            "messages": int(r.messages), "team": r.owner_function, "first_step": get_action_details(r.issue_type_id)["step"],
        } for r in shown.itertuples()],
    }


def store_report(ctx: AskContext, store: str, week: str = "") -> dict:
    s = _pick_store(ctx, store)
    wk = _pick_week(ctx, week)
    mine = ctx.m[ctx.m["store_id_resolved"].eq(s["store_id_resolved"])]
    cur, prev = mine[mine["week_start"].eq(wk)], mine[mine["week_start"].eq(wk - pd.Timedelta(days=7))]
    before = _complaints(prev)["issue_type_id"].value_counts()
    probs = (_complaints(cur).groupby(["issue_type_id", "issue_type", "owner_function"])
             .agg(complaints=("feedback_id", "size"), worst=("severity", _worst)).reset_index())
    probs = probs.assign(rank=probs["worst"].map(SEVERITY_RANK)).sort_values(["rank", "complaints"], ascending=[True, False])
    warn = ctx.alerts[ctx.alerts["store_id"].eq(s["store_id_resolved"]) & (pd.to_datetime(ctx.alerts["as_of_week_start"]) <= wk)]
    _remember(ctx, _most_urgent_first(cur)["feedback_id"].head(20))
    return {
        "store_id": s["store_id_resolved"], "store": s["store_name"], "city": s["city"], "region": s["region"],
        "format": s["format"], "week": _week_words(wk), "messages": len(cur), "messages_last_week": len(prev),
        "fix_today": int(cur["severity"].eq("critical").sum()),
        "need_a_person_to_check": int(cur["needs_any_review"].astype(bool).sum()),
        "problems": [{
            "problem_id": r.issue_type_id, "problem": r.issue_type, "urgency": urgency_words(r.worst),
            "complaints": int(r.complaints), "complaints_last_week": int(before.get(r.issue_type_id, 0)),
            "team": r.owner_function, "first_step": get_action_details(r.issue_type_id)["step"],
        } for r in probs.itertuples()],
        "warnings_so_far": [{"week": w.as_of_week_start, "problem": w.issue_type, "complaints": int(w.observed),
                             "normally": round(float(w.expected), 1)} for w in warn.itertuples()],
    }


def problem_report(ctx: AskContext, problem: str, region: str = "", week: str = "") -> dict:
    code = _pick_issue(ctx, problem)
    df, region_name = _region(ctx, region)
    wk = _pick_week(ctx, week)
    mine = df[df["issue_type_id"].eq(code)]
    cur, prev = mine[mine["week_start"].eq(wk)], mine[mine["week_start"].eq(wk - pd.Timedelta(days=7))]
    info = ctx.m[ctx.m["issue_type_id"].eq(code)].iloc[0]
    by_store = cur.assign(store=cur["store_name"].fillna("no store named")).groupby("store").agg(
        complaints=("feedback_id", "size"), worst=("severity", _worst)).reset_index()
    last = prev.assign(store=prev["store_name"].fillna("no store named"))["store"].value_counts()
    by_store = by_store.assign(rank=by_store["worst"].map(SEVERITY_RANK)).sort_values(["rank", "complaints"], ascending=[True, False])
    weeks = [w for w in _weeks(ctx) if w <= wk][-6:]
    warn = ctx.alerts[ctx.alerts["issue_type_id"].eq(code) & (pd.to_datetime(ctx.alerts["as_of_week_start"]) <= wk)]
    _remember(ctx, _most_urgent_first(cur)["feedback_id"].head(20))
    return {
        "problem_id": code, "problem": info["issue_type"], "what_it_means": str(info.get("issue_description") or ""),
        "team": info["owner_function"], "minimum_urgency": urgency_words(info["policy_floor"]),
        "why_that_minimum": str(info.get("policy_reason") or "") or None, "what_to_do": _action(code),
        "region": region_name, "week": _week_words(wk), "messages": len(cur), "messages_last_week": len(prev),
        "fix_today": int(cur["severity"].eq("critical").sum()),
        "stores": [{"store": r.store, "complaints": int(r.complaints), "last_week": int(last.get(r.store, 0)),
                    "urgency": urgency_words(r.worst)} for r in by_store.head(15).itertuples()],
        "stores_total": len(by_store),
        "last_6_weeks": [{"week_starting": f"{w:%d %b}", "messages": int(mine["week_start"].eq(w).sum())} for w in weeks],
        "warnings_so_far": [{"week": w.as_of_week_start, "store": w.store_name, "complaints": int(w.observed)}
                            for w in warn.itertuples()],
    }


def rank_stores(ctx: AskContext, region: str = "", week: str = "", problem: str = "", team: str = "",
                sort_by: str = "complaints", limit: int = 10) -> dict:
    sorts = ("complaints", "fix_today", "urgent_or_serious", "rise_since_last_week")
    if sort_by not in sorts:
        raise ValueError(f"sort_by must be one of: {', '.join(sorts)}.")
    df, region_name = _region(ctx, region)
    wk = _pick_week(ctx, week)
    df = _filter(ctx, df.dropna(subset=["store_id_resolved"]), problem=problem, team=team)
    cur, prev = df[df["week_start"].eq(wk)], df[df["week_start"].eq(wk - pd.Timedelta(days=7))]
    before = _complaints(prev)["store_id_resolved"].value_counts()
    rows = []
    for sid, g in cur.groupby("store_id_resolved"):
        comp = _complaints(g)
        rows.append({"store": g["store_name"].iloc[0], "city": g["city"].iloc[0], "region": g["region"].iloc[0],
                     "complaints": len(comp), "complaints_last_week": int(before.get(sid, 0)),
                     "rise_since_last_week": len(comp) - int(before.get(sid, 0)),
                     "fix_today": int(g["severity"].eq("critical").sum()),
                     "urgent_or_serious": int(g["severity"].isin(["critical", "high"]).sum()),
                     "top_problem": comp["issue_type"].value_counts().index[0] if len(comp) else None})
    rows.sort(key=lambda r: (r[sort_by], r["complaints"]), reverse=True)
    return {"region": region_name, "week": _week_words(wk), "sorted_by": sort_by, "stores_with_messages": len(rows),
            "stores": rows[:max(1, min(int(limit), 25))]}


GROUPS = {
    "problem": "issue_type", "store": "store_name", "region": "region", "team": "owner_function",
    "urgency": "severity", "channel": "channel", "language": "lang", "rating": "rating", "day": "day",
    "week": "week_start", "needs_check": "needs_any_review",
}


def count_messages(ctx: AskContext, group_by: str, region: str = "", period: str = "week", week: str = "",
                   date_from: str = "", date_to: str = "", store: str = "", problem: str = "", team: str = "",
                   urgency: str = "", channel: str = "", language: str = "", needs_check: bool = False,
                   words: str = "", complaints_only: bool = False) -> dict:
    if group_by not in GROUPS:
        raise ValueError(f"group_by must be one of: {', '.join(GROUPS)}.")
    df, region_name = _region(ctx, region)
    df, when = _period(ctx, df, period, week, date_from, date_to)
    df = _filter(ctx, df, store=store, problem=problem, team=team, urgency=urgency, channel=channel,
                 language=language, needs_check=needs_check, words=words, complaints_only=complaints_only)
    if group_by == "day":
        keys = df["created_at"].dt.strftime("%a %d %b")
    elif group_by == "week":
        keys = df["week_start"].dt.strftime("week of %d %b")
    else:
        keys = df[GROUPS[group_by]]
    names = {"urgency": urgency_words, "channel": lambda v: CHANNELS.get(v, v), "language": lambda v: LANGUAGES.get(v, v),
             "needs_check": lambda v: "needs a person to check" if bool(v) else "no check needed",
             "region": lambda v: v, "rating": lambda v: f"{int(v)} of 5"}
    keys = keys.map(lambda v: "not given" if pd.isna(v) else names.get(group_by, lambda x: x)(v))
    counts = keys.value_counts()
    if group_by in ("day", "week"):
        counts = counts.reindex(pd.unique(keys.iloc[df["created_at"].to_numpy().argsort()]))
    total = int(counts.sum())
    return {"region": region_name, "period": when, "grouped_by": group_by, "total": total,
            "groups": [{"group": str(k), "messages": int(v), "share": f"{100 * v / max(total, 1):.0f}%"}
                       for k, v in counts.head(40).items()]}


def find_messages(ctx: AskContext, region: str = "", period: str = "week", week: str = "", date_from: str = "",
                  date_to: str = "", store: str = "", problem: str = "", team: str = "", urgency: str = "",
                  channel: str = "", language: str = "", needs_check: bool = False, words: str = "",
                  sort: str = "most_urgent", limit: int = 8) -> dict:
    if sort not in ("most_urgent", "newest"):
        raise ValueError("sort must be most_urgent or newest.")
    df, region_name = _region(ctx, region)
    df, when = _period(ctx, df, period, week, date_from, date_to)
    df = _filter(ctx, df, store=store, problem=problem, team=team, urgency=urgency, channel=channel,
                 language=language, needs_check=needs_check, words=words)
    df = _most_urgent_first(df) if sort == "most_urgent" else df.sort_values("created_at", ascending=False)
    shown = df.head(max(1, min(int(limit), 15)))
    _remember(ctx, df["feedback_id"].head(30))
    return {"region": region_name, "period": when, "matches": len(df),
            "messages": [_message_json(r) for r in shown.itertuples()]}


def weekly_trend(ctx: AskContext, region: str = "", store: str = "", problem: str = "", team: str = "",
                 urgency: str = "", weeks: int = 8) -> dict:
    df, region_name = _region(ctx, region)
    df = _filter(ctx, df, store=store, problem=problem, team=team, urgency=urgency)
    wanted = [w for w in _weeks(ctx) if w <= pd.Timestamp(ctx.week)][-max(2, min(int(weeks), 26)):]
    rows = [{"week_starting": f"{w:%d %b %Y}", "messages": int(df["week_start"].eq(w).sum()),
             "complaints": len(_complaints(df[df["week_start"].eq(w)])),
             "fix_today": int((df["week_start"].eq(w) & df["severity"].eq("critical")).sum())} for w in wanted]
    first, last = rows[0]["messages"], rows[-1]["messages"]
    return {"region": region_name, "filters": {k: v for k, v in dict(store=store, problem=problem, team=team,
                                                                    urgency=urgency).items() if v},
            "weeks": rows, "change_first_to_last_week": last - first}


def warnings_list(ctx: AskContext, region: str = "", week: str = "", include_past: bool = False, store: str = "",
                  problem: str = "") -> dict:
    df, region_name = _region(ctx, region)
    wk = _pick_week(ctx, week)
    al = ctx.alerts.assign(week=pd.to_datetime(ctx.alerts["as_of_week_start"]))
    al = al[al["week"] <= wk] if include_past else al[al["week"].eq(wk)]
    if region_name != ALL_REGIONS:
        al = al[al["store_id"].isin(df["store_id_resolved"].dropna().unique())]
    if store:
        al = al[al["store_id"].eq(_pick_store(ctx, store)["store_id_resolved"])]
    if problem:
        al = al[al["issue_type_id"].eq(_pick_issue(ctx, problem))]
    al = al.sort_values("week", ascending=False)
    for ids in al["evidence_feedback_ids"].head(5):
        _remember(ctx, str(ids).split(";"))
    return {
        "region": region_name, "week": _week_words(wk), "include_past": bool(include_past), "count": len(al),
        "warnings": [{
            "week": f"{w.week:%d %b %Y}", "store": w.store_name, "problem": w.issue_type, "complaints": int(w.observed),
            "normally": round(float(w.expected), 1), "stage": w.detection_stage, "team": w.owner_function,
            "first_step": w.recommended_action,
        } for w in al.head(15).itertuples()],
    }


def compare_regions(ctx: AskContext, week: str = "") -> dict:
    wk = _pick_week(ctx, week)
    cur = ctx.m[ctx.m["week_start"].eq(wk)].assign(region=lambda d: d["region"].fillna("Online orders (no store)"))
    prev = ctx.m[ctx.m["week_start"].eq(wk - pd.Timedelta(days=7))]
    before = prev["region"].fillna("Online orders (no store)").value_counts()
    rows = []
    for name, g in cur.groupby("region"):
        comp = _complaints(g)
        rows.append({"region": name, "messages": len(g), "messages_last_week": int(before.get(name, 0)),
                     "complaints": len(comp), "share_that_are_complaints": f"{100 * len(comp) / max(len(g), 1):.0f}%",
                     "fix_today": int(g["severity"].eq("critical").sum()),
                     "urgent_or_serious": int(g["severity"].isin(["critical", "high"]).sum()),
                     "top_problem": comp["issue_type"].value_counts().index[0] if len(comp) else None})
    rows.sort(key=lambda r: r["urgent_or_serious"], reverse=True)
    return {"week": _week_words(wk), "regions": rows}


def explain_message(ctx: AskContext, message_id: str) -> dict:
    hit = ctx.m[ctx.m["feedback_id"].str.upper().eq(str(message_id).strip().upper())]
    if hit.empty:
        raise ValueError(f"No message with reference '{message_id}'.")
    r = hit.iloc[0]
    if pd.Timestamp(r["created_at"]) >= _limit_day(ctx):
        raise ValueError("That message is from after the week the dashboard shows.")
    _remember(ctx, [r["feedback_id"]])
    return {
        **_message_json(next(hit.itertuples())), "full_text": str(r["text"]),
        "why_this_urgency": str(r["escalation_reason"]),
        "minimum_urgency_for_this_problem": urgency_words(r["policy_floor"]),
        "how_sure_about_problem_type": round(float(r["issue_margin"]), 2),
        "clear_action_to_take": bool(int(r["actionable"])), "store_matched_by": str(r["store_method"]),
        "corrected_by_a_person": bool(r.get("has_human_correction", False)), "what_to_do": _action(r["issue_type_id"]),
    }


def find_stores(ctx: AskContext, words: str = "", city: str = "", region: str = "", limit: int = 15) -> dict:
    stores = _stores(ctx)
    if city:
        stores = stores[stores["city"].str.lower().eq(city.strip().lower())]
    if region:
        stores = stores[stores["region"].str.lower().eq(region.strip().lower())]
    if str(words).strip():
        from rapidfuzz import fuzz, utils
        score = stores.apply(lambda r: fuzz.WRatio(str(words), f"{r.store_name} {r.locality} {r.city}",
                                                   processor=utils.default_process), axis=1)
        stores = stores.assign(score=score)[score >= 70].sort_values("score", ascending=False)
    else:
        stores = stores.sort_values("store_name")
    return {"found": len(stores), "stores": [{
        "store_id": r.store_id_resolved, "store": r.store_name, "area": r.locality, "city": r.city,
        "region": r.region, "format": r.format} for r in stores.head(max(1, min(int(limit), 40))).itertuples()]}


# ==============================================================================
# The tool list every AI service gets
# ==============================================================================
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict
    required: tuple[str, ...]
    fn: Callable[..., dict]

    def schema(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": list(self.required)}


def _s(description: str, enum: list[str] | None = None) -> dict:
    out = {"type": "string", "description": description}
    if enum:
        out["enum"] = enum
    return out


def _n(description: str) -> dict:
    return {"type": "integer", "description": description}


def _b(description: str) -> dict:
    return {"type": "boolean", "description": description}


REGION = _s('Region name, "all" or "online". Leave empty for the region the dashboard shows.')
WEEK = _s("Any date in the week, as YYYY-MM-DD. Leave empty for the week the dashboard shows.")
STORE = _s("Store ID, name or area, e.g. Baner. Misspellings are fine.")
PROBLEM = _s("Problem type ID like IT06, or a word from its name like hygiene.")
TEAM = _s("Team that fixes it, e.g. Store Ops, HR, Merchandising, Supply Chain, Digital.")
URGENCY = _s("critical (fix today), high (within a day), medium (this week) or low (minor).",
             ["critical", "high", "medium", "low"])
PERIOD = {
    "period": _s("week (one reporting week), last_4_weeks, last_12_weeks, all (every week so far) or dates.",
                 ["week", "last_4_weeks", "last_12_weeks", "all", "dates"]),
    "week": WEEK,
    "date_from": _s("With period=dates: first day, YYYY-MM-DD."),
    "date_to": _s("With period=dates: last day, YYYY-MM-DD."),
}
FILTERS = {
    "region": REGION, "store": STORE, "problem": PROBLEM, "team": TEAM, "urgency": URGENCY,
    "channel": _s("Where the message came from.", list(CHANNELS.values())),
    "language": _s("Language of the message.", list(LANGUAGES.values())),
    "needs_check": _b("True for only messages a person should check (the system was unsure)."),
    "words": _s("Words that must appear in the message text."),
}

TOOLS = [
    Tool("get_overview", "The headline numbers for one week: messages, complaints, urgent counts, warnings, the top "
         "problems with last week's counts, and messages per region. Start here for general questions.",
         {"region": REGION, "week": WEEK}, (), overview),
    Tool("get_problems", "Problems to fix this week, one row per problem at one store, most urgent first, with the team "
         "and first step.", {"region": REGION, "week": WEEK, "store": STORE, "problem": PROBLEM, "team": TEAM,
                             "urgency": URGENCY, "limit": _n("How many rows, up to 25.")}, (), problems_to_fix),
    Tool("get_store", "Everything about one store for one week: its problems with last week's counts, urgent counts "
         "and every warning it has had.", {"store": STORE, "week": WEEK}, ("store",), store_report),
    Tool("get_problem", "Everything about one problem type: what it means, who fixes it and how, its minimum urgency, "
         "which stores have it this week, the last 6 weeks and its warnings.",
         {"problem": PROBLEM, "region": REGION, "week": WEEK}, ("problem",), problem_report),
    Tool("rank_stores", "Stores ranked for one week, e.g. the worst stores, or the stores where complaints rose most.",
         {"region": REGION, "week": WEEK, "problem": PROBLEM, "team": TEAM,
          "sort_by": _s("What to rank by.", ["complaints", "fix_today", "urgent_or_serious", "rise_since_last_week"]),
          "limit": _n("How many stores, up to 25.")}, (), rank_stores),
    Tool("count_messages", "Count messages split into groups, e.g. by channel, language, rating, day or team, with any "
         "filters. Use it for 'how many' and 'which share' questions.",
         {"group_by": _s("How to split the count.", list(GROUPS)), **PERIOD, **FILTERS,
          "complaints_only": _b("True to count only complaints, not praise or general comments.")},
         ("group_by",), count_messages),
    Tool("find_messages", "Customer messages that match the filters, with each message's text, store, problem and "
         "urgency. Use it to read what customers actually said.",
         {**PERIOD, **FILTERS, "sort": _s("Order.", ["most_urgent", "newest"]),
          "limit": _n("How many messages, up to 15.")}, (), find_messages),
    Tool("get_trend", "Week-by-week counts up to the dashboard's week, to see whether something is rising or falling.",
         {"region": REGION, "store": STORE, "problem": PROBLEM, "team": TEAM, "urgency": URGENCY,
          "weeks": _n("How many weeks back, 2 to 26.")}, (), weekly_trend),
    Tool("get_warnings", "Warnings: a store with a sudden jump in complaints about one problem, with the count against "
         "its normal level.", {"region": REGION, "week": WEEK, "store": STORE, "problem": PROBLEM,
                                "include_past": _b("True to list every warning so far, not just that week's.")},
         (), warnings_list),
    Tool("get_regions", "Every region side by side for one week, worst first.", {"week": WEEK}, (), compare_regions),
    Tool("get_message", "One message in full, with why it got its urgency and how its store was matched.",
         {"message_id": _s("The message reference, like FB-3VUO4DET.")}, ("message_id",), explain_message),
    Tool("find_stores", "Look up stores by name, area, city or region, with their IDs.",
         {"words": _s("Part of a store name or area."), "city": _s("City name."), "region": _s("Region name."),
          "limit": _n("How many stores, up to 40.")}, (), find_stores),
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def run_tool(ctx: AskContext, name: str, args: dict | None) -> tuple[str, bool]:
    """Run one lookup for the model. Returns (JSON text, is_error); a bad input is an error the model can fix."""
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return json.dumps({"error": f"There is no tool called {name}."}), True
    clean = {k: v for k, v in (args or {}).items() if k in tool.properties and v is not None and v != ""}
    try:
        text = json.dumps(tool.fn(ctx, **clean), ensure_ascii=False, default=str)
    except ValueError as exc:
        return json.dumps({"error": str(exc)}), True
    except TypeError as exc:
        return json.dumps({"error": f"Wrong inputs for {name}: {exc}"}), True
    except Exception as exc:  # a bug in a lookup must not end the chat; the model can try another way
        return json.dumps({"error": f"{name} failed ({type(exc).__name__}). Try different inputs or another tool."}), True
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + ' ... (cut short; narrow the question with filters)'
    return text, False
