"""Everything the dashboard shows, computed without any web framework.

The React website (FULL_CODE/web) asks api/dashboard.py for JSON, and that file calls these functions.
Nothing here writes files except the active-dataset choice in local_state/.
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from voice.actions import STEPS, get_action_details
from voice.datasets import original_artifacts_dir, resolve_original_data_dir
from voice.escalation import CHAIN_WIDE, is_escalated, is_watch
from voice.kit import URGENCY, trend_words
from voice.workflow import STATUS_LABELS, attach_local_state, dataset_db_path

BASE = Path(__file__).resolve().parents[1]
ART = BASE / "artifacts"
STATE_FILE = BASE / "local_state" / "active_dataset.json"

ALL_REGIONS = "All regions"
CHAIN_WIDE_OPTION = "Chain-wide (no store)"          # region choice for messages that name no store
SEVERITY_ORDER = ["critical", "high", "medium", "low"]
SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITY_ORDER)}
SEVERITY_LABELS = {"critical": "Critical", "high": "High", "medium": "Medium", "low": "Low"}
CHANNEL_LABELS = {"online_review": "Online review", "in_app": "App rating", "staff_shift_note": "Staff shift note",
                  "call_centre_ticket": "Call to the help line"}
LANG_NAMES = {"en": "English", "hi": "Hinglish", "ta": "Tamil", "mr": "Marathi"}
STORE_METHOD_LABELS = {"store_id": "from the store ID", "text_exact": "from the place named in the text",
                       "text_fuzzy": "from a misspelled place name", "ambiguous": "several stores match",
                       "unresolved": "no store named"}
REVIEW_FILTERS = {
    "all": "Everything",
    "any": "Any reason",
    "unsure_problem": "Not sure of the problem type",
    "unsure_store": "Not sure which store",
    "serious_not_english": "Serious and not in English",
    "corrected": "Already corrected",
    "none": "Nothing to check",
}
REASON_WORDS = {
    "System unsure about the category": "the system is not sure what kind of problem this is",
    "Mentions a safety or hygiene word but rated low": "it mentions safety or hygiene but was rated as minor",
    "No store named": "no store is named",
    "Several stores match": "it could be about more than one store",
    "Store matched from a misspelling": "the store name was misspelled",
    "Serious and not in English": "it is serious and not in English",
}
TREND_SENTENCE = {"Rising": "More than last week", "Falling": "Fewer than last week",
                  "Steady": "About the same as last week", "No data": "New this week"}


def plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def urgency_words(severity: str) -> str:
    return URGENCY.get(str(severity).lower(), (str(severity).capitalize(), ""))[0]


@lru_cache(maxsize=1)
def review_margin() -> float:
    """The model's own cut-off, so the page can never disagree with it."""
    return float(json.loads((BASE / "trained_models" / "model_card.json").read_text(encoding="utf-8"))["review_margin"])


def recommended_action_text(issue_type_id: str, owner_function: str) -> str:
    code = str(issue_type_id)
    idx = int(code[2:]) - 1 if code.startswith("IT") and code[2:].isdigit() else -1
    step = STEPS[idx] if 0 <= idx < len(STEPS) else "Review the feedback"
    return f"{owner_function}: {step}. Assign an owner and record the outcome."


# ----------------------------------------------------------------------------------------------------------------------
# Which dataset is open. One person uses this website on their own computer, so one choice for everyone is right.
# ----------------------------------------------------------------------------------------------------------------------
_state_lock = threading.Lock()


def default_dataset() -> dict:
    audit = original_artifacts_dir() / "build_audit.json"
    try:
        public = json.loads(audit.read_text(encoding="utf-8")).get("public_pack", True)
    except (OSError, ValueError):
        public = True
    return {"dataset_key": "original", "dataset_name": "Original competition dataset" if public else "Provided dataset",
            "artifacts_dir": str(original_artifacts_dir()), "source_dir": str(resolve_original_data_dir()),
            "build_seconds": None, "dataset_hash": ""}


def active_dataset() -> dict:
    with _state_lock:
        try:
            saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if Path(saved["artifacts_dir"]).is_dir():
                return {**default_dataset(), **saved}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return default_dataset()


def set_active_dataset(meta: dict | None) -> dict:
    """Open a processed dataset for every page, or go back to the original one with None."""
    with _state_lock:
        if meta is None:
            STATE_FILE.unlink(missing_ok=True)
        else:
            keep = {k: meta.get(k) for k in default_dataset()}
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(json.dumps(keep, default=str, indent=2), encoding="utf-8")
    return active_dataset()


def active_artifacts_dir() -> Path:
    return Path(active_dataset()["artifacts_dir"])


def active_source_dir() -> Path:
    return Path(active_dataset()["source_dir"] or resolve_original_data_dir())


def active_db_path() -> Path | None:
    return dataset_db_path(active_dataset()["dataset_key"])


CACHE_TOKEN_FILES = ("feedback_enriched.csv", "alerts_detailed.csv", "taxonomy.csv", "detector_trace.csv",
                     "incidents.csv", "build_audit.json", "dataset_meta.json")


def cache_token(art_dir: Path) -> str:
    """Changes whenever a file the dashboard reads changes, so old numbers are never shown."""
    resolved = Path(art_dir).resolve()
    parts = [str(resolved)]
    for name in CACHE_TOKEN_FILES:
        p = resolved / name
        parts.append(f"{name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" if p.is_file() else f"{name}:missing")
    return "|".join(parts)


# ----------------------------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------------------------
def load_taxonomy(artifacts_dir: str | Path = ART) -> pd.DataFrame:
    """taxonomy.csv from artifacts_dir; only the original artifacts fall back to the committed copy."""
    art_dir = Path(artifacts_dir)
    if (art_dir / "taxonomy.csv").is_file():
        return pd.read_csv(art_dir / "taxonomy.csv")
    if art_dir.resolve() != ART.resolve():
        raise FileNotFoundError(f"Missing taxonomy.csv in alternative artifacts directory: {art_dir}")
    for p in (BASE / "trained_models" / "components" / "asset_taxonomy.csv", BASE.parent / "data" / "issue_taxonomy.csv"):
        if p.exists():
            return pd.read_csv(p)
    return pd.DataFrame(columns=["issue_type_id", "issue_type", "description", "owner_function", "policy_severity_floor",
                                 "policy_reason", "is_actionable_category"])


def uncertainty_reasons(df: pd.DataFrame) -> pd.Series:
    reasons = np.full(len(df), "", dtype=object)

    def add(mask: pd.Series, label: str) -> None:
        nonlocal reasons
        m = mask.to_numpy(dtype=bool)
        reasons = np.where(m, np.where(reasons != "", reasons + "; " + label, label), reasons)

    safety = df["safety_word"].notna() & df["safety_word"].ne("") if "safety_word" in df else pd.Series(False, index=df.index)
    add(df["needs_review"].eq(1) & ~safety, "System unsure about the category")
    add(safety, "Mentions a safety or hygiene word but rated low")
    add(df["store_method"].eq("unresolved"), "No store named")
    add(df["store_method"].eq("ambiguous"), "Several stores match")
    add(df["store_method"].eq("text_fuzzy"), "Store matched from a misspelling")
    add(df["is_serious_multilingual"], "Serious and not in English")
    return pd.Series(np.where(reasons == "", "None", reasons), index=df.index)


def escalation_reasons(df: pd.DataFrame) -> pd.Series:
    """Why a record is or is not escalated, by the one rule in voice/escalation.py."""
    why = df["policy_reason"].fillna("").astype(str).str.strip()
    why = np.where(why.ne(""), " (company minimum: " + df["policy_floor"].fillna("low").astype(str) + "; " + why + ")", "")
    sev = df["severity"].astype(str)
    res = np.select(
        [is_escalated(df), is_watch(df), df["actionable"].eq(1)],
        ["Escalate: actionable and " + sev + why, "Watch list, needs verification: " + sev + " but not actionable" + why,
         "Not escalated: " + df["owner_function"].fillna("None").astype(str) + " can act on it in the normal cadence"],
        default="Not escalated: no specific action to take",
    )
    return pd.Series(res, index=df.index)


@lru_cache(maxsize=4)
def _load(artifacts_dir: str, token: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    art_dir = Path(artifacts_dir)
    m = pd.read_csv(art_dir / "feedback_enriched.csv", parse_dates=["created_at", "week_start", "week_end"], low_memory=False)
    alerts = pd.read_csv(art_dir / "alerts_detailed.csv")
    tax = load_taxonomy(art_dir)

    tax_desc = dict(zip(tax["issue_type_id"], tax["description"].fillna(""))) if "description" in tax else {}
    tax_reason = dict(zip(tax["issue_type_id"], tax["policy_reason"].fillna(""))) if "policy_reason" in tax else {}
    actions = {(r.issue_type_id, r.owner_function): recommended_action_text(r.issue_type_id, r.owner_function)
               for r in m[["issue_type_id", "owner_function"]].drop_duplicates().itertuples(index=False)}
    m["severity_label"] = m["severity"].map(SEVERITY_LABELS).fillna(m["severity"].astype(str).str.upper())
    m["issue_description"] = m["issue_type_id"].map(tax_desc).fillna("")
    m["policy_reason"] = m["issue_type_id"].map(tax_reason).fillna("")
    m["recommended_action"] = [actions.get((i, o), "Review the feedback") for i, o in zip(m["issue_type_id"], m["owner_function"])]
    m["is_serious_multilingual"] = m["lang"].ne("en") & m["severity"].isin(["high", "critical"])
    m["is_uncertain_store"] = m["store_method"].isin(["unresolved", "ambiguous", "text_fuzzy"])
    m["needs_any_review"] = m["needs_review"].eq(1) | m["is_uncertain_store"] | m["is_serious_multilingual"]
    m["uncertainty_reasons"] = uncertainty_reasons(m)
    m["escalation_reason"] = escalation_reasons(m)

    if not alerts.empty:
        alerts["as_of_week_dt"] = pd.to_datetime(alerts["as_of_week_start"])
        first = alerts.groupby(["store_id", "issue_type_id"])["as_of_week_dt"].transform("min")
        alerts["first_detected_week_dt"] = first
        alerts["first_detected_week"] = first.dt.strftime("%Y-%m-%d")
        alerts["weeks_since_first"] = ((alerts["as_of_week_dt"] - first).dt.days // 7).astype(int)
        alerts["detection_stage"] = np.where(alerts["weeks_since_first"].eq(0), "Initial detection",
                                             "Repeat / escalation (+" + alerts["weeks_since_first"].astype(str) + "w)")
        store_meta = (m[["store_id_resolved", "region", "city", "format"]].dropna(subset=["store_id_resolved"])
                      .drop_duplicates("store_id_resolved").rename(columns={"store_id_resolved": "store_id"}))
        alerts = alerts.merge(store_meta, on="store_id", how="left")
        tax_meta = tax[[c for c in ["issue_type_id", "issue_type", "owner_function", "policy_severity_floor", "policy_reason"]
                        if c in tax]].drop_duplicates("issue_type_id")
        alerts = alerts.merge(tax_meta, on="issue_type_id", how="left")
        owners = alerts.get("owner_function", pd.Series("Store Ops", index=alerts.index))
        alerts["recommended_action"] = [recommended_action_text(i, o if pd.notna(o) else "Store Ops")
                                        for i, o in zip(alerts["issue_type_id"], owners)]
    else:
        for c in ["as_of_week_dt", "first_detected_week_dt", "first_detected_week", "weeks_since_first", "detection_stage",
                  "region", "city", "format", "issue_type", "owner_function", "policy_severity_floor", "policy_reason",
                  "recommended_action"]:
            alerts[c] = pd.Series(dtype="object")
    return m, alerts, tax


def load_artifacts(artifacts_dir: str | Path = ART, token: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Enriched feedback, warnings and the problem list. Cached until a file changes."""
    art = Path(artifacts_dir)
    m, alerts, tax = _load(str(art), token or cache_token(art))
    return m.copy(), alerts.copy(), tax


@lru_cache(maxsize=4)
def _trace(artifacts_dir: str, token: str) -> pd.DataFrame:
    path = Path(artifacts_dir) / "detector_trace.csv"
    return pd.read_csv(path, dtype={"store_id": str}) if path.is_file() else pd.DataFrame()


def load_trace(artifacts_dir: str | Path, token: str | None = None) -> pd.DataFrame:
    """Real weekly detector values written at build time (empty when an older build has none)."""
    art = Path(artifacts_dir)
    return _trace(str(art), token or cache_token(art))


# ----------------------------------------------------------------------------------------------------------------------
# Slicing by week and region
# ----------------------------------------------------------------------------------------------------------------------
def causal_alerts_up_to(alerts: pd.DataFrame, as_of_week) -> pd.DataFrame:
    """Only warnings raised on or before as_of_week, newest first. Never a later week."""
    if alerts.empty:
        return alerts.copy()
    cutoff = pd.Timestamp(as_of_week)
    return alerts[pd.to_datetime(alerts["as_of_week_start"]) <= cutoff].sort_values(
        ["as_of_week_start", "ranking_score"], ascending=[False, False]).copy()


def causal_alert_history(m: pd.DataFrame, store_id: str, issue_type_id: str, as_of_week) -> pd.DataFrame:
    """Weekly complaints about one problem at one store, up to as_of_week (no future weeks)."""
    cutoff = pd.Timestamp(as_of_week)
    weeks = sorted(w for w in pd.to_datetime(m["week_start"].unique()) if w <= cutoff)
    if not weeks:
        return pd.DataFrame(columns=["week_start", "store_feedback", "complaints", "rate_pct"])
    sub = m[m["store_id_resolved"].eq(store_id) & (pd.to_datetime(m["week_start"]) <= cutoff)]
    base = pd.DataFrame({"week_start": weeks})
    if sub.empty:
        return base.assign(store_feedback=0, complaints=0, rate_pct=0.0)
    agg = (sub.assign(is_target=sub["issue_type_id"].eq(issue_type_id).astype(int)).groupby("week_start", as_index=False)
           .agg(store_feedback=("feedback_id", "size"), complaints=("is_target", "sum")))
    out = base.merge(agg, on="week_start", how="left")
    out["store_feedback"] = out["store_feedback"].fillna(0).astype(int)
    out["complaints"] = out["complaints"].fillna(0).astype(int)
    out["rate_pct"] = np.where(out["store_feedback"] > 0, 100.0 * out["complaints"] / out["store_feedback"], 0.0)
    return out


def scope_rows(m: pd.DataFrame, region: str) -> pd.DataFrame:
    if region == ALL_REGIONS:
        return m
    if region == CHAIN_WIDE_OPTION:
        return m[m["region"].isna()]
    return m[m["region"].eq(region)]


def held_back_alarms(trace: pd.DataFrame, scoped: pd.DataFrame, week) -> pd.DataFrame:
    """Store + problem pairs over the alarm line this week that raised no new warning."""
    if trace.empty:
        return trace
    return trace[trace["week_start"].eq(pd.Timestamp(week).strftime("%Y-%m-%d"))
                 & trace["store_id"].isin(set(scoped["store_id_resolved"].dropna().unique()))
                 & trace["decision"].isin(["suppressed_repeat", "over_weekly_limit"])]


def apply_feedback_filters(df: pd.DataFrame, *, start_date=None, end_date=None, store_filter: str = "All stores",
                           issue_filter: list[str] | None = None, severity_filter: list[str] | None = None,
                           actionability_filter: str = "All", channel_filter: list[str] | None = None,
                           lang_filter: list[str] | None = None, review_filter: str = "all", workflow_filter: str = "All",
                           department_filter: str = "All", search_query: str = "") -> pd.DataFrame:
    """One filter pipeline for every message list."""
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    if start_date is not None:
        mask &= df["created_at"].dt.date >= pd.Timestamp(start_date).date()
    if end_date is not None:
        mask &= df["created_at"].dt.date <= pd.Timestamp(end_date).date()
    if store_filter == "Unresolved / Unknown store":
        mask &= df["store_id_resolved"].isna()
    elif store_filter and store_filter != "All stores":
        mask &= df["store_name"].eq(store_filter) | df["store_id_resolved"].eq(store_filter)
    if department_filter and department_filter != "All":
        mask &= df["owner_function"].eq(department_filter)
    if issue_filter:
        mask &= df["issue_type"].isin(issue_filter) | df["issue_type_id"].isin(issue_filter)
    if severity_filter:
        mask &= df["severity"].isin(severity_filter)
    if actionability_filter in ("yes", "Actionable (1)"):
        mask &= df["actionable"].eq(1)
    elif actionability_filter in ("no", "Not actionable (0)"):
        mask &= df["actionable"].eq(0)
    if channel_filter:
        mask &= df["channel"].isin(channel_filter)
    if lang_filter:
        mask &= df["lang"].isin(lang_filter)
    review = {"Any review trigger": "any", "System unsure about the category": "unsure_problem", "Uncertain store": "unsure_store",
              "Serious multilingual (non-en high/critical)": "serious_not_english", "Has human correction": "corrected",
              "No review flag": "none", "All": "all"}.get(review_filter, review_filter)
    if review == "any":
        mask &= df["needs_any_review"]
    elif review == "unsure_problem":
        mask &= df["needs_review"].eq(1)
    elif review == "unsure_store":
        mask &= df["is_uncertain_store"]
    elif review == "serious_not_english":
        mask &= df["is_serious_multilingual"]
    elif review == "corrected" and "has_human_correction" in df:
        mask &= df["has_human_correction"].fillna(False).astype(bool)
    elif review == "none":
        mask &= ~df["needs_any_review"]
    if workflow_filter and workflow_filter != "All" and "workflow_status" in df:
        target = {v: k for k, v in STATUS_LABELS.items()}.get(workflow_filter, workflow_filter.lower())
        mask &= df["workflow_status"].eq(target)
    q = (search_query or "").strip()
    if q:
        found = pd.Series(False, index=df.index)
        for col in ("text", "feedback_id", "store_name", "store_id_resolved", "issue_type", "issue_type_id", "city", "owner_function"):
            if col in df:
                found |= df[col].astype("string").str.contains(q, case=False, regex=False, na=False)
        mask &= found
    return df[mask].copy()


def sort_most_urgent(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(_r=df["severity"].map(SEVERITY_RANK).fillna(9)).sort_values(
        ["_r", "created_at"], ascending=[True, False], kind="stable").drop(columns="_r")


# ----------------------------------------------------------------------------------------------------------------------
# Turning rows into plain-words JSON for the website
# ----------------------------------------------------------------------------------------------------------------------
def _clean(v):
    if v is None:
        return None
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return None if f != f else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return None if pd.isna(v) else v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def records(df: pd.DataFrame, columns: list[str] | None = None) -> list[dict]:
    """JSON-ready rows: no NaN, numpy types or timestamps."""
    use = df if columns is None else df[[c for c in columns if c in df.columns]]
    return [{k: _clean(v) for k, v in row.items()} for row in use.to_dict("records")]


def message_json(row) -> dict:
    """One customer message, with every label already in plain words."""
    get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
    sev = str(get("severity")).lower()
    reasons = [REASON_WORDS.get(r.strip(), r.strip().lower()) for r in str(get("uncertainty_reasons") or "None").split(";")]
    reasons = [r for r in reasons if r and r != "none"]
    corrected = bool(get("has_human_correction", False)) if pd.notna(get("has_human_correction", False)) else False
    rating = get("rating")
    store = get("store_name")
    details = get_action_details(get("issue_type_id"), get("owner_function"), sev)
    margin = get("issue_margin")
    return {
        "id": str(get("feedback_id")),
        "text": str(get("text")),
        "severity": sev,
        "urgency": urgency_words(sev),
        "problem": str(get("issue_type")),
        "problem_id": str(get("issue_type_id")),
        "team": str(get("owner_function")),
        "step": details["step"],
        "store": str(store) if pd.notna(store) else None,
        "store_id": str(get("store_id_resolved")) if pd.notna(get("store_id_resolved")) else None,
        "region": str(get("region")) if pd.notna(get("region")) else None,
        "when": pd.Timestamp(get("created_at")).isoformat(),
        "channel": CHANNEL_LABELS.get(get("channel"), str(get("channel"))),
        "language": LANG_NAMES.get(get("lang"), str(get("lang"))),
        "rating": int(rating) if pd.notna(rating) else None,
        "check_reasons": reasons,
        "corrected": corrected,
        "actionable": bool(int(get("actionable"))),
        "technical": {
            "margin": round(float(margin), 3) if pd.notna(margin) else None,
            "review_below": review_margin(),
            "company_minimum": str(get("policy_floor")),
            "escalation": str(get("escalation_reason")),
            "raw_store": str(get("store_id_original_raw")) if pd.notna(get("store_id_original_raw")) else "missing",
            "store_match": STORE_METHOD_LABELS.get(get("store_method"), str(get("store_method"))),
            "evidence_ok": bool(get("evidence_ok")) if pd.notna(get("evidence_ok")) else False,
            "correction": ({"problem_id": str(get("human_issue_type_id")), "severity": str(get("human_severity")),
                            "actionable": _clean(get("human_actionable")), "store_id": _clean(get("human_store_id")),
                            "reason": _clean(get("human_correction_reason")), "reviewer": _clean(get("human_reviewer"))}
                           if corrected else None),
        },
    }


def messages_json(df: pd.DataFrame) -> list[dict]:
    return [message_json(r) for r in df.to_dict("records")]


def change_words(now: int, before: int | None) -> tuple[str, str]:
    """Plain words for a week-on-week change, and whether it is worse, better or flat."""
    if before is None:
        return "No data for last week", "flat"
    if now == before:
        return "Same as last week", "flat"
    diff = abs(now - before)
    return (f"{diff:,} more than last week", "up") if now > before else (f"{diff:,} fewer than last week", "down")


def trend_sentence(trend_pp) -> tuple[str, str]:
    words, direction = trend_words(trend_pp)
    return TREND_SENTENCE.get(words, words), direction


def week_label(week, warnings: int = 0) -> str:
    start = pd.Timestamp(week)
    end = start + pd.Timedelta(days=6)
    same = start.month == end.month and start.year == end.year
    return f"{start:%d}–{end:%d %b %Y}" if same else f"{start:%d %b} to {end:%d %b %Y}"


def region_label(region: str) -> str:
    return {ALL_REGIONS: "Every region", CHAIN_WIDE_OPTION: "Online orders (no store)"}.get(region, region)


def brief_label(scope: str) -> str:
    return f"{CHAIN_WIDE}: online orders (no store)" if scope == CHAIN_WIDE else scope


def with_local_state(m: pd.DataFrame) -> pd.DataFrame:
    return attach_local_state(m, db_path=active_db_path())
