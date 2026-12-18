"""The only place SAFFRON Dispatch reads business data. It uses the website's own view of the active dataset
(api.dashboard.view), the existing ranking (voice.backend.summary) and the existing next steps (problems_json), so a
briefing shows exactly what the website shows for the same week, region, store and team. Nothing here writes files.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from api.dashboard import dates, problems_json, view
from voice import dashboard_data as dd
from voice.backend import summary

ALL_TEAMS = "All teams"
TOP = 5
QUOTE_CHARS = 160


def dataset() -> dict:
    """Which data is open, and a version that changes whenever its files change."""
    meta = dd.active_dataset()
    token = dd.cache_token(dd.active_artifacts_dir())
    return {"key": meta["dataset_key"], "name": meta["dataset_name"], "version": hashlib.sha256(token.encode()).hexdigest()[:12]}


def teams(m: pd.DataFrame) -> list[str]:
    return sorted(t for t in m["owner_function"].dropna().astype(str).unique() if not t.lower().startswith("none"))


def options(week: str | None, region: str | None) -> dict:
    v = view(week, region)
    s = (v.scoped[v.scoped["week_start"].le(v.week)][["store_id_resolved", "store_name", "region"]]
         .dropna(subset=["store_id_resolved"]).drop_duplicates("store_id_resolved").sort_values("store_name"))
    counts = v.cur["store_id_resolved"].value_counts()
    return {"stores": [{"id": r.store_id_resolved, "name": str(r.store_name), "region": dd._clean(r.region),
                        "messages": int(counts.get(r.store_id_resolved, 0))} for r in s.itertuples()],
            "departments": teams(v.m), "week": v.week.strftime("%Y-%m-%d"), "week_label": dates(v.week), "region": v.region}


def _quote(text) -> str:
    t = " ".join(str(text).split())
    if "Customer:" in t:          # a call transcript: keep what the customer said, like the classifier does
        said = [part.split("Agent:")[0].strip() for part in t.split("Customer:")[1:]]
        t = " ".join(s for s in said if s) or t
    return t if len(t) <= QUOTE_CHARS else t[: QUOTE_CHARS - 1].rstrip() + "…"


def scoped_data(week: str | None, region: str | None, store_id: str | None, department: str | None) -> dict:
    """Rows, flags and ranking for one selection. The same steps as the website's one-store page."""
    v = view(week, region)
    rows = v.scoped[v.scoped["week_start"].le(v.week)]
    store_name = "All stores" if not store_id else None
    if store_id:
        rows = rows[rows["store_id_resolved"].eq(store_id)]
        if rows.empty:
            raise LookupError("This store has no messages up to this week in this region.")
        store_name = str(rows["store_name"].dropna().iloc[0]) if rows["store_name"].notna().any() else store_id
    if department and department != ALL_TEAMS:
        if department not in teams(v.m):
            raise LookupError(f"There is no team called {department} in this data.")
        rows = rows[rows["owner_function"].eq(department)]
    flags = v.ff
    if not flags.empty:
        if store_id:
            flags = flags[flags["store_id"].eq(store_id)]
        if department and department != ALL_TEAMS and "owner_function" in flags:
            flags = flags[flags["owner_function"].eq(department)]
    cur = rows[rows["week_start"].eq(v.week)]
    prev = rows[rows["week_start"].eq(v.week - pd.Timedelta(days=7))]
    top = summary(rows, v.week, flags=flags) if not cur.empty else pd.DataFrame()
    return {"v": v, "rows": rows, "cur": cur, "prev": prev, "flags": flags, "top": top, "store_name": store_name}


def stats(cur: pd.DataFrame) -> dict:
    return {"feedback": len(cur), "complaints": int(cur["is_operational"].astype(bool).sum()),
            "critical": int(cur["severity"].eq("critical").sum()), "high": int(cur["severity"].eq("high").sum()),
            "actionable": int(cur["actionable"].sum()), "needs_check": int(pd.to_numeric(cur["needs_review"], errors="coerce").fillna(0).sum())}


def briefing_data(week: str | None, region: str | None, store_id: str | None, department: str | None) -> dict:
    d = scoped_data(week, region, store_id, department)
    v, cur = d["v"], d["cur"]
    problems = problems_json(d["top"].head(TOP), d["prev"]) if not d["top"].empty else []
    texts = cur.set_index("feedback_id")
    items = []
    for no, p in enumerate(problems, 1):
        examples = []
        for fid in p["evidence_ids"][:3]:
            if fid in texts.index:
                r = texts.loc[fid]
                examples.append({"id": fid, "text": _quote(r["text"]), "store": dd._clean(r["store_name"]) or "Store not named",
                                 "channel": dd.CHANNEL_LABELS.get(r["channel"], r["channel"])})
        items.append({"no": no, "problem": p["problem"], "problem_id": p["problem_id"], "team": p["team"], "severity": p["severity"],
                      "urgency": p["urgency"], "complaints": p["complaints"], "stores": p["stores"], "step": p["step"],
                      "change": p["change"], "evidence_ids": p["evidence_ids"], "examples": examples})
    emerging = [{"store": str(r.get("store_name") or r["store_id"]), "problem": str(r.get("issue_type") or r["issue_type_id"]),
                 "observed": int(round(float(r["observed"]))), "expected": round(float(r["expected"]), 1)}
                for r in d["flags"].to_dict("records")]
    return {"dataset": dataset(), "week": v.week.strftime("%Y-%m-%d"), "week_label": dates(v.week), "region": v.region,
            "store": {"id": store_id, "name": d["store_name"]}, "department": department or ALL_TEAMS,
            "stats": stats(cur), "last_week": stats(d["prev"]), "items": items, "emerging": emerging}
