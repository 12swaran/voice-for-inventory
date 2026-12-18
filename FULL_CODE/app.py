"""Voice of Store — Management Intelligence Dashboard.

Run from the project root:
    streamlit run FULL_CODE/app.py
"""
from __future__ import annotations

from html import escape
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from voice.actions import STEPS, get_action_details
from voice.assistant import AskContext, ask as ask_zenvo, available_providers
from voice.backend import aggregate, build, problem_groups, summary
from voice.datasets import (
    REQUIRED_FILES,
    extract_dataset_zip,
    list_processed_datasets,
    original_artifacts_dir,
    process_dataset,
    resolve_original_data_dir,
    validate_dataset_dir,
)
from voice.escalation import CHAIN_WIDE, brief_scope, escalation_rule, is_escalated, is_serious, is_watch, load_evidence, precision_statement
from voice.lab import CHANNELS, classify_one, classify_table, official_command, read_feedback_csv, run_detector, same_flags
from voice.replay import render_replay
from voice.briefing import hero, ranked_list
from voice import ghost_ui
from voice.kit import badge as kit_badge, field as kit_field, table as kit_table, trend_html, trend_words, urgency_badge, urgency_words
from voice.workflow import (
    SEVERITIES,
    STATUS_LABELS,
    alert_item_key,
    attach_local_state,
    dataset_db_path,
    delete_human_correction,
    get_audit_log,
    get_human_corrections,
    upsert_human_correction,
    workflow_summary,
)

ART = BASE / "artifacts"

_CACHE_TOKEN_FILES = (
    "feedback_enriched.csv",
    "alerts_detailed.csv",
    "taxonomy.csv",
    "detector_trace.csv",
    "incidents.csv",
    "build_audit.json",
    "dataset_meta.json",
)
_WIDGET_PREFIXES_TO_CLEAR = (
    "exec_ev_",
    "em_ev_",
    "em_drill_",
    "em_select_alert_",
    "reg_crit_",
    "brief_",
    "lab_as_of_",
    "store_ev_",
    "act_",
    "rev_",
    "exp_",
    "dl_",
    "ask_",
    "gm_",
)
_WIDGET_KEYS_TO_CLEAR = (
    "report_week",
    "region_filter",
    "reg_brief_picker",
    "store_select",
    "exec_drill_issue",
    "act_group",
    "act_group_dept",
    "lab_as_of",
    "lab_run",
    "ws_one",
    "ws_batch",
)


def _default_dataset_state() -> dict[str, object]:
    """Default session-state values pointing to the built-in original dataset."""
    return {
        "vos_dataset_key": "original",
        "vos_dataset_name": "Original competition dataset",
        "vos_artifacts_dir": str(original_artifacts_dir()),
        "vos_source_dir": str(resolve_original_data_dir()),
        "vos_build_seconds": None,
        "vos_dataset_hash": "",
    }


def _init_dataset_state() -> None:
    """Ensure active-dataset session state keys are initialized."""
    defaults = _default_dataset_state()
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if not st.session_state.get("vos_artifacts_dir"):
        st.session_state["vos_artifacts_dir"] = defaults["vos_artifacts_dir"]
    if not st.session_state.get("vos_dataset_key"):
        st.session_state["vos_dataset_key"] = defaults["vos_dataset_key"]
    if not st.session_state.get("vos_dataset_name"):
        st.session_state["vos_dataset_name"] = defaults["vos_dataset_name"]


def active_artifacts_dir() -> Path:
    """Return the currently active artifacts directory from session state (defaults to ART)."""
    raw = st.session_state.get("vos_artifacts_dir")
    if raw:
        return Path(str(raw))
    return original_artifacts_dir()


def active_db_path() -> Path | None:
    """Return the dataset-scoped workflow SQLite DB path for the active dataset."""
    return dataset_db_path(st.session_state.get("vos_dataset_key"))


def _artifacts_cache_token(art_dir: Path) -> str:
    """Build a cache-busting token from resolved path and artifact file mtimes/sizes."""
    resolved = Path(art_dir).resolve()
    parts = [str(resolved)]
    for name in _CACHE_TOKEN_FILES:
        p = resolved / name
        if p.is_file():
            stat = p.stat()
            parts.append(f"{name}:{stat.st_mtime_ns}:{stat.st_size}")
        else:
            parts.append(f"{name}:missing")
    return "|".join(parts)


def _clear_dataset_widget_state(*, reset_manager_inputs: bool = False) -> None:
    """Clear dataset-dependent widget selections so stale choices do not break reruns."""
    for key in list(st.session_state.keys()):
        if key in _WIDGET_KEYS_TO_CLEAR or key.startswith(_WIDGET_PREFIXES_TO_CLEAR):
            st.session_state.pop(key, None)
    if reset_manager_inputs:
        for key in ("dm_dataset_source", "dm_local_dir", "dm_dataset_name", "dm_zip_uploader", "vos_zip_cache"):
            st.session_state.pop(key, None)


def _reset_to_original_dataset() -> None:
    """Restore session state to the built-in original competition dataset and rerun."""
    for key, val in _default_dataset_state().items():
        st.session_state[key] = val
    st.session_state.pop("vos_dm_validation_cache", None)
    _clear_dataset_widget_state(reset_manager_inputs=True)
    st.rerun()


def _activate_dataset(meta: dict) -> None:
    """Make a processed dataset the active one for every page."""
    for key in ("dataset_key", "dataset_name", "artifacts_dir", "source_dir", "build_seconds", "dataset_hash"):
        st.session_state[f"vos_{key}"] = meta[key]
    _clear_dataset_widget_state(reset_manager_inputs=False)
    st.rerun()


PAGES = [
    "Overview",
    "Ask",
    "Action centre",
    "Emerging issues",
    "Explore",
    "Weekly reports",
    "Data workspace",
    "Evaluation lab",
]
# The page keys above stay fixed (tests and saved links use them); people see these names instead.
PAGE_LABELS = {
    "Overview": "Home",
    "Ask": "Ask Zenvo",
    "Action centre": "What to fix",
    "Emerging issues": "Warnings",
    "Explore": "Find a store",
    "Weekly reports": "Reports",
    "Data workspace": "Try it",
    "Evaluation lab": "For judges",
}
PAGE_ICONS = {
    "Overview": ":material/home:",
    "Ask": ":material/forum:",
    "Action centre": ":material/build:",
    "Emerging issues": ":material/campaign:",
    "Explore": ":material/storefront:",
    "Weekly reports": ":material/description:",
    "Data workspace": ":material/science:",
    "Evaluation lab": ":material/fact_check:",
}
PAGE_HELP = {
    "Overview": "The week in one look.",
    "Ask": "Ask a question in your own words and get an answer from the customer messages.",
    "Action centre": "Every problem customers reported, the team that should fix it, and what they should do. The most serious come first.",
    "Emerging issues": "A warning means one store suddenly gets many more complaints about the same thing than usual.",
    "Explore": "Pick one store to see its complaints, or search every customer message.",
    "Weekly reports": "A one-page summary for each region, ready to download and share.",
    "Data workspace": "Type a complaint and see how the system reads it, check a whole file, or load different data.",
    "Evaluation lab": "Scores, the method and the official detector, for judges and reviewers.",
}
SUBVIEW_LABELS = {
    "Incidents": "Grouped by problem",
    "All complaints": "Every complaint",
    "Needs review": "Needs a person to check",
    "One store": "One store",
    "Search feedback": "Search all messages",
    "This week": "Warnings this week",
    "Store replay": "Replay a store over time",
    "Brief": "This week's report",
    "Compare regions": "Compare regions",
    "Classify a file": "Check a whole file",
    "Switch dataset": "Use different data",
    "Run the detector": "Run the warning finder",
    "Test a complaint": "Test a complaint",
    "Scores and precision": "How accurate is it?",
    "Run it yourself": "Run it from a terminal",
    "Method and records": "How it works",
}
def view_picker(options: list[str], key: str) -> str:
    """The row of buttons that switches between the parts of one page."""
    return st.radio("View", options, horizontal=True, label_visibility="collapsed", key=key,
                    format_func=lambda v: SUBVIEW_LABELS.get(v, v))
UNKNOWN_REGION = "Store not identified"
CHAIN_WIDE_OPTION = "Chain-wide (no store)"          # region selector entry; same scope as the chain-wide brief
STORE_METHOD_LABELS = {
    "store_id": "from the store ID",
    "text_exact": "from the place named in the text",
    "text_fuzzy": "from a misspelled place name",
    "ambiguous": "several stores match",
    "unresolved": "no store named",
}

SEVERITY_ORDER = ["critical", "high", "medium", "low"]
CHART_GREEN = "#3f7d4e"
SEVERITY_COLORS = {
    "critical": "#dc2626",
    "high": "#d97706",
    "medium": "#2563eb",
    "low": "#71717a",
}
SEVERITY_BG = {
    "critical": "#fef2f2",
    "high": "#fffbeb",
    "medium": "#eff6ff",
    "low": "#f1f5f9",
}
SEVERITY_LABELS = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}
LANG_LABELS = {
    "en": "English (en)",
    "hi": "Hinglish / Hindi (hi)",
    "ta": "Tamil (ta)",
    "mr": "Marathi (mr)",
}
CHANNEL_LABELS = {
    "online_review": "Online Review",
    "in_app": "In-App Rating",
    "staff_shift_note": "Staff Shift Note",
    "call_centre_ticket": "Call-Centre Ticket",
}
REVIEW_FILTER_OPTIONS = [
    "All",
    "Any review trigger",
    "System unsure about the category",
    "Uncertain store",
    "Serious multilingual (non-en high/critical)",
    "Has human correction",
    "No review flag",
]


def _review_margin() -> float:
    """The model's own cut-off, so the page can never disagree with it."""
    return float(json.loads((BASE / "trained_models" / "model_card.json").read_text(encoding="utf-8"))["review_margin"])


def severity_scale() -> alt.Scale:
    """Consistent Altair color scale across all severity visualizations."""
    return alt.Scale(
        domain=SEVERITY_ORDER,
        range=[SEVERITY_COLORS[s] for s in SEVERITY_ORDER],
    )


def _style_chart(
    chart: alt.Chart | alt.LayerChart,
    *,
    height: int = 270,
    legend_bottom: bool = True,
    label_limit: int = 220,
) -> alt.Chart | alt.LayerChart:
    """Apply consistent high-contrast light styling and responsive legend placement."""
    legend_cfg: dict[str, object] = {
        "labelColor": "#27272a",
        "titleColor": "#27272a",
        "labelFontSize": 11,
        "titleFontSize": 11,
        "labelLimit": 160,
    }
    if legend_bottom:
        legend_cfg.update({"orient": "bottom", "direction": "horizontal", "titleOrient": "left"})
    return (
        chart.properties(height=height, padding={"top": 8, "right": 12, "bottom": 8, "left": 6})
        .configure(background="#ffffff")
        .configure_view(stroke="transparent")
        .configure_axis(
            labelColor="#71717a",
            titleColor="#27272a",
            gridColor="#f4f4f5",
            domainColor="#e4e4e7",
            tickColor="#e4e4e7",
            labelFontSize=11,
            titleFontSize=12,
            labelLimit=label_limit,
        )
        .configure_legend(**legend_cfg)
    )


def severity_badge_html(sev: str) -> str:
    """Render an accessible badge displaying both severity color and text."""
    s = str(sev).lower()
    fg = SEVERITY_COLORS.get(s, "#334155")
    bg = SEVERITY_BG.get(s, "#f1f5f9")
    label = SEVERITY_LABELS.get(s, s.upper())
    return (
        f'<span class="vos-badge" style="display:inline-block;padding:2px 8px;border-radius:999px;'
        f'font-size:0.75rem;font-weight:700;letter-spacing:0.04em;vertical-align:middle;'
        f'color:{fg};background:{bg};border:1px solid {fg};">{label}</span>'
    )


def _recommended_action_text(issue_type_id: str, owner_function: str) -> str:
    code = str(issue_type_id)
    if code.startswith("IT") and code[2:].isdigit():
        idx = int(code[2:]) - 1
        step = STEPS[idx] if 0 <= idx < len(STEPS) else "Review the feedback"
    else:
        step = "Review the feedback"
    return f"{owner_function}: {step}. Assign an owner and record the outcome."


def _load_taxonomy_df(artifacts_dir: str | Path = ART) -> pd.DataFrame:
    """Load taxonomy.csv from artifacts_dir; only fall back to defaults for original ART."""
    art_dir = Path(artifacts_dir)
    tax_path = art_dir / "taxonomy.csv"
    if tax_path.is_file():
        return pd.read_csv(tax_path)
    if art_dir.resolve() != ART.resolve():
        raise FileNotFoundError(
            f"Missing taxonomy.csv in alternative artifacts directory: {art_dir}"
        )
    candidates = [
        BASE / "trained_models" / "components" / "asset_taxonomy.csv",
        BASE.parent / "data" / "issue_taxonomy.csv",
    ]
    for p in candidates:
        if p.exists():
            return pd.read_csv(p)
    return pd.DataFrame(
        columns=[
            "issue_type_id",
            "issue_type",
            "description",
            "owner_function",
            "policy_severity_floor",
            "policy_reason",
            "is_actionable_category",
        ]
    )


def _compute_uncertainty_reasons(df: pd.DataFrame) -> pd.Series:
    reasons = np.full(len(df), "", dtype=object)

    def _append(mask: pd.Series, label: str) -> None:
        nonlocal reasons
        m_arr = mask.to_numpy(dtype=bool)
        has_prev = reasons != ""
        reasons = np.where(
            m_arr,
            np.where(has_prev, reasons + "; " + label, label),
            reasons,
        )

    safety = df["safety_word"].notna() & df["safety_word"].ne("") if "safety_word" in df else pd.Series(False, index=df.index)
    _append(df["needs_review"].eq(1) & ~safety, "System unsure about the category")
    _append(safety, "Mentions a safety or hygiene word but rated low")
    _append(df["store_method"].eq("unresolved"), "No store named")
    _append(df["store_method"].eq("ambiguous"), "Several stores match")
    _append(df["store_method"].eq("text_fuzzy"), "Store matched from a misspelling")
    _append(df["is_serious_multilingual"], "Serious and not in English")
    return pd.Series(np.where(reasons == "", "None", reasons), index=df.index)


def _compute_escalation_reasons(df: pd.DataFrame) -> pd.Series:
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


@st.cache_data(show_spinner="Loading Voice of Store analytical artifacts...")
def load_artifacts(
    artifacts_dir: str | Path = ART,
    cache_token: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load enriched feedback, emerging alerts, and taxonomy metadata from artifacts_dir."""
    _ = cache_token
    art_dir = Path(artifacts_dir)
    m = pd.read_csv(
        art_dir / "feedback_enriched.csv",
        parse_dates=["created_at", "week_start", "week_end"],
        low_memory=False,
    )
    alerts = pd.read_csv(art_dir / "alerts_detailed.csv")
    tax = _load_taxonomy_df(art_dir)

    # Taxonomy lookup maps (description & policy_reason)
    tax_desc = dict(zip(tax["issue_type_id"], tax["description"].fillna(""))) if "description" in tax else {}
    tax_reason = dict(zip(tax["issue_type_id"], tax["policy_reason"].fillna(""))) if "policy_reason" in tax else {}
    action_map = {
        (r.issue_type_id, r.owner_function): _recommended_action_text(r.issue_type_id, r.owner_function)
        for r in m[["issue_type_id", "owner_function"]].drop_duplicates().itertuples(index=False)
    }

    m["severity_label"] = m["severity"].map(SEVERITY_LABELS).fillna(m["severity"].astype(str).str.upper())
    m["issue_description"] = m["issue_type_id"].map(tax_desc).fillna("")
    m["policy_reason"] = m["issue_type_id"].map(tax_reason).fillna("")
    m["recommended_action"] = [
        action_map.get((it, own), "Review the feedback")
        for it, own in zip(m["issue_type_id"], m["owner_function"])
    ]
    m["is_serious_multilingual"] = m["lang"].ne("en") & m["severity"].isin(["high", "critical"])
    m["is_uncertain_store"] = m["store_method"].isin(["unresolved", "ambiguous", "text_fuzzy"])
    m["needs_any_review"] = m["needs_review"].eq(1) | m["is_uncertain_store"] | m["is_serious_multilingual"]
    m["uncertainty_reasons"] = _compute_uncertainty_reasons(m)
    m["escalation_reason"] = _compute_escalation_reasons(m)

    # Enrich alerts with store region/format, taxonomy info, and causal first_detected_week
    if not alerts.empty:
        alerts["as_of_week_dt"] = pd.to_datetime(alerts["as_of_week_start"])
        first_det = (
            alerts.groupby(["store_id", "issue_type_id"])["as_of_week_dt"]
            .transform("min")
        )
        alerts["first_detected_week_dt"] = first_det
        alerts["first_detected_week"] = first_det.dt.strftime("%Y-%m-%d")
        alerts["weeks_since_first"] = ((alerts["as_of_week_dt"] - first_det).dt.days // 7).astype(int)
        alerts["detection_stage"] = np.where(
            alerts["weeks_since_first"].eq(0),
            "Initial detection",
            "Repeat / escalation (+" + alerts["weeks_since_first"].astype(str) + "w)",
        )
        store_meta = (
            m[["store_id_resolved", "region", "city", "format"]]
            .dropna(subset=["store_id_resolved"])
            .drop_duplicates("store_id_resolved")
            .rename(columns={"store_id_resolved": "store_id"})
        )
        alerts = alerts.merge(store_meta, on="store_id", how="left")
        tax_meta = tax[
            [c for c in ["issue_type_id", "issue_type", "owner_function", "policy_severity_floor", "policy_reason"] if c in tax]
        ].drop_duplicates("issue_type_id")
        alerts = alerts.merge(tax_meta, on="issue_type_id", how="left")
        alerts["recommended_action"] = [
            _recommended_action_text(it, own if pd.notna(own) else "Store Ops")
            for it, own in zip(alerts["issue_type_id"], alerts.get("owner_function", pd.Series("Store Ops", index=alerts.index)))
        ]
    else:
        for c in [
            "as_of_week_dt",
            "first_detected_week_dt",
            "first_detected_week",
            "weeks_since_first",
            "detection_stage",
            "region",
            "city",
            "format",
            "issue_type",
            "owner_function",
            "policy_severity_floor",
            "policy_reason",
            "recommended_action",
        ]:
            alerts[c] = pd.Series(dtype="object")

    return m, alerts, tax


@st.cache_data(show_spinner=False)
def load_trace(artifacts_dir: str | Path, cache_token: str = "") -> pd.DataFrame:
    """Real weekly detector values written at build time (empty when an older build has none)."""
    _ = cache_token
    path = Path(artifacts_dir) / "detector_trace.csv"
    return pd.read_csv(path, dtype={"store_id": str}) if path.is_file() else pd.DataFrame()


def causal_alerts_up_to(alerts_df: pd.DataFrame, as_of_week) -> pd.DataFrame:
    """Return only alerts whose as_of_week_start is on or before as_of_week (strictly causal)."""
    if alerts_df.empty:
        return alerts_df.copy()
    cutoff = pd.Timestamp(as_of_week)
    dt_col = pd.to_datetime(alerts_df["as_of_week_start"])
    return alerts_df[dt_col <= cutoff].sort_values(
        ["as_of_week_start", "ranking_score"], ascending=[False, False]
    ).copy()


def causal_alert_history(
    master_df: pd.DataFrame,
    store_id: str,
    issue_type_id: str,
    as_of_week,
) -> pd.DataFrame:
    """Build weekly store complaint series strictly up to as_of_week (no future weeks)."""
    cutoff = pd.Timestamp(as_of_week)
    calendar_weeks = sorted(
        w for w in pd.to_datetime(master_df["week_start"].unique()) if w <= cutoff
    )
    if not calendar_weeks:
        return pd.DataFrame(columns=["week_start", "store_feedback", "complaints", "rate_pct"])

    sub = master_df[
        master_df["store_id_resolved"].eq(store_id)
        & (pd.to_datetime(master_df["week_start"]) <= cutoff)
    ]
    base = pd.DataFrame({"week_start": calendar_weeks})
    if sub.empty:
        base["store_feedback"] = 0
        base["complaints"] = 0
        base["rate_pct"] = 0.0
        return base

    agg = (
        sub.assign(is_target=sub["issue_type_id"].eq(issue_type_id).astype(int))
        .groupby("week_start", as_index=False)
        .agg(store_feedback=("feedback_id", "size"), complaints=("is_target", "sum"))
    )
    out = base.merge(agg, on="week_start", how="left")
    out["store_feedback"] = out["store_feedback"].fillna(0).astype(int)
    out["complaints"] = out["complaints"].fillna(0).astype(int)
    out["rate_pct"] = np.where(
        out["store_feedback"] > 0,
        100.0 * out["complaints"] / out["store_feedback"],
        0.0,
    )
    return out


def apply_feedback_filters(
    df: pd.DataFrame,
    *,
    start_date=None,
    end_date=None,
    store_filter: str = "All stores",
    issue_filter: list[str] | None = None,
    severity_filter: list[str] | None = None,
    actionability_filter: str = "All",
    channel_filter: list[str] | None = None,
    lang_filter: list[str] | None = None,
    review_filter: str = "All",
    workflow_filter: str = "All",
    department_filter: str = "All",
    search_query: str = "",
) -> pd.DataFrame:
    """Unified filter pipeline across Feedback explorer, Needs Review, and Action centre."""
    out = df
    if out.empty:
        return out

    mask = pd.Series(True, index=out.index)
    if start_date is not None:
        mask &= out["created_at"].dt.date >= pd.Timestamp(start_date).date()
    if end_date is not None:
        mask &= out["created_at"].dt.date <= pd.Timestamp(end_date).date()
    if store_filter == "Unresolved / Unknown store":
        mask &= out["store_id_resolved"].isna()
    elif store_filter and store_filter != "All stores":
        mask &= out["store_name"].eq(store_filter)
    if department_filter and department_filter != "All":
        mask &= out["owner_function"].eq(department_filter)
    if issue_filter:
        mask &= out["issue_type"].isin(issue_filter)
    if severity_filter:
        mask &= out["severity"].isin(severity_filter)
    if actionability_filter == "Actionable (1)":
        mask &= out["actionable"].eq(1)
    elif actionability_filter == "Not actionable (0)":
        mask &= out["actionable"].eq(0)
    if channel_filter:
        mask &= out["channel"].isin(channel_filter)
    if lang_filter:
        mask &= out["lang"].isin(lang_filter)

    if review_filter == "Any review trigger":
        mask &= out["needs_any_review"]
    elif review_filter == "System unsure about the category":
        mask &= out["needs_review"].eq(1)
    elif review_filter == "Uncertain store":
        mask &= out["is_uncertain_store"]
    elif review_filter == "Serious multilingual (non-en high/critical)":
        mask &= out["is_serious_multilingual"]
    elif review_filter == "Has human correction" and "has_human_correction" in out:
        mask &= out["has_human_correction"].fillna(False)
    elif review_filter == "No review flag":
        mask &= ~out["needs_any_review"]

    if workflow_filter and workflow_filter != "All" and "workflow_status" in out:
        target_status = {v: k for k, v in STATUS_LABELS.items()}.get(workflow_filter, workflow_filter.lower())
        mask &= out["workflow_status"].eq(target_status)

    q = (search_query or "").strip()
    if q:
        # Use literal comparisons even for IDs and punctuation in free text.
        found = pd.Series(False, index=out.index)
        for col in ("text", "feedback_id", "store_name", "store_id_resolved", "issue_type", "issue_type_id", "city", "owner_function"):
            if col in out:
                found |= out[col].astype("string").str.contains(q, case=False, regex=False, na=False)
        mask &= found

    return out[mask].copy()


def clear_filters(prefix):
    for suffix in ("scope_mode", "results_page", "custom_dates", "search", "store", "dept", "act", "review",
                   "issue", "sev", "chan", "lang", "wf"):
        st.session_state.pop(f"{prefix}_{suffix}", None)


REVIEW_LABELS = {
    "All": "Everything",
    "Any review trigger": "Any reason",
    "System unsure about the category": "Not sure of the problem type",
    "Uncertain store": "Not sure which store",
    "Serious multilingual (non-en high/critical)": "Serious and not in English",
    "Has human correction": "Already corrected",
    "No review flag": "Nothing to check",
}
SCOPE_LABELS = {"Selected reporting week": "This week", "All weeks": "All weeks", "Custom date range": "Pick dates"}


def _render_filter_panel(
    df: pd.DataFrame,
    *,
    key_prefix: str,
    week: pd.Timestamp,
    default_review: str = "All",
    show_department: bool = False,
    allow_multi_week_scope: bool = True,
    full_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A search box, a time choice and a closed 'More filters' panel. Returns the matching rows."""
    base_source = df
    week_start_d = pd.Timestamp(week).date()
    week_end_d = (pd.Timestamp(week) + pd.Timedelta(days=6)).date()
    start_date, end_date = week_start_d, week_end_d
    with st.container(border=True, key=f"{key_prefix}_filters"):
        search_col, scope_col, reset = st.columns([3, 2, 0.8], vertical_alignment="bottom")
        search_query = search_col.text_input(
            "Search", key=f"{key_prefix}_search", icon=":material/search:",
            placeholder="Type a word, a store name or a reference",
        )
        if allow_multi_week_scope and full_df is not None:
            choices = list(SCOPE_LABELS)
            scope_mode = scope_col.radio("Date scope", choices, index=1 if key_prefix == "exp" else 0, horizontal=True,
                                         key=f"{key_prefix}_scope_mode", format_func=SCOPE_LABELS.get)
            if scope_mode != choices[0]:
                base_source = full_df
                start_date = end_date = None
            if scope_mode == choices[2] and not full_df.empty:
                low, high = full_df.created_at.min().date(), full_df.created_at.max().date()
                custom_key = f"{key_prefix}_custom_dates"
                if any(not low <= d <= high for d in st.session_state.get(custom_key, ())):
                    st.session_state.pop(custom_key, None)
                picked = st.date_input("From and to", value=(low, high), min_value=low, max_value=high, key=custom_key)
                if len(picked) != 2:
                    st.info("Pick an end date too.")
                    st.stop()
                start_date, end_date = picked
        reset.button("Clear", key=f"{key_prefix}_reset", on_click=clear_filters, args=(key_prefix,), width="stretch")

        active = sum(bool(st.session_state.get(f"{key_prefix}_{k}")) for k in ("issue", "sev", "lang", "chan"))
        for field, default in (("store", "All stores"), ("dept", "All"), ("review", "All"), ("act", "All")):
            active += st.session_state.get(f"{key_prefix}_{field}", default_review if field == "review" else default) != default
        with st.expander(f"More filters ({active} on)" if active else "More filters"):
            r1 = st.columns(4 if show_department else 3)
            store_opts = ["All stores"]
            if base_source["store_id_resolved"].isna().any():
                store_opts.append("Unresolved / Unknown store")
            store_opts.extend(sorted(base_source["store_name"].dropna().unique().tolist()))
            store_filter = r1[0].selectbox("Store", store_opts, key=f"{key_prefix}_store",
                                           format_func=lambda s: "Store not named" if s == "Unresolved / Unknown store" else s)
            if show_department:
                dept_opts = ["All"] + sorted(base_source["owner_function"].dropna().unique().tolist())
                department_filter = r1[1].selectbox("Team", dept_opts, key=f"{key_prefix}_dept",
                                                    format_func=lambda d: "Every team" if d == "All" else d)
            else:
                department_filter = "All"
            nxt = 2 if show_department else 1
            review_idx = REVIEW_FILTER_OPTIONS.index(default_review) if default_review in REVIEW_FILTER_OPTIONS else 0
            review_filter = r1[nxt].selectbox("Why it needs checking", REVIEW_FILTER_OPTIONS, index=review_idx,
                                              key=f"{key_prefix}_review", format_func=REVIEW_LABELS.get)
            actionability_filter = r1[nxt + 1].selectbox(
                "Clear action to take?", ["All", "Actionable (1)", "Not actionable (0)"], key=f"{key_prefix}_act",
                format_func={"All": "Either", "Actionable (1)": "Yes", "Not actionable (0)": "No"}.get)
            r2 = st.columns(4)
            issue_filter = r2[0].multiselect("Problem type", sorted(base_source["issue_type"].dropna().unique().tolist()),
                                             key=f"{key_prefix}_issue", placeholder="Any")
            severity_filter = r2[1].multiselect("How urgent", [s for s in SEVERITY_ORDER if s in set(base_source["severity"].dropna())],
                                                format_func=urgency_words, key=f"{key_prefix}_sev", placeholder="Any")
            channel_filter = r2[2].multiselect("Where it came from", sorted(base_source["channel"].dropna().unique().tolist()),
                                               format_func=lambda c: CHANNEL_LABELS.get(c, c), key=f"{key_prefix}_chan", placeholder="Any")
            lang_filter = r2[3].multiselect("Language", sorted(base_source["lang"].dropna().unique().tolist()),
                                            format_func=lambda l: LANG_NAMES.get(l, l), key=f"{key_prefix}_lang", placeholder="Any")
    return apply_feedback_filters(
        base_source,
        start_date=start_date,
        end_date=end_date,
        store_filter=store_filter,
        issue_filter=issue_filter,
        severity_filter=severity_filter,
        actionability_filter=actionability_filter,
        channel_filter=channel_filter,
        lang_filter=lang_filter,
        review_filter=review_filter,
        workflow_filter="All",
        department_filter=department_filter,
        search_query=search_query,
    )


def _format_display_records(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "feedback_id",
        "created_at",
        "store_name",
        "region",
        "channel",
        "lang",
        "severity_label",
        "issue_type_id",
        "issue_type",
        "actionable",
        "owner_function",
        "text",
        "issue_margin",
        "needs_review",
        "store_method",
        "uncertainty_reasons",
        "recommended_action",
        "escalation_reason",
        "workflow_status",
        "workflow_owner",
        "has_human_correction",
        "human_issue_type_id",
        "human_severity",
    ]
    present = [c for c in cols if c in df.columns]
    out = df[present].copy()
    if "severity_label" in out.columns:
        out = out.rename(columns={"severity_label": "severity"})
    return out


def render_metrics(df: pd.DataFrame, alerts_in_scope: pd.DataFrame, prev: pd.DataFrame | None = None) -> None:
    """Render top KPI strip, with the change from the previous week when that week exists."""
    def stats(d: pd.DataFrame) -> list[int]:
        return [
            len(d),
            int(d["actionable"].sum()),
            int(d["severity"].eq("critical").sum()),
            int(d["severity"].eq("high").sum()),
            int(d[d["is_operational"].astype(bool)]["store_id_resolved"].nunique()),
        ]

    now = stats(df)
    before = stats(prev) if prev is not None and not prev.empty else None
    labels = ["Feedback", "Actionable", "Critical", "High", "Stores with complaints"]
    helps = [
        "All feedback received in the selected week.",
        "Specific problems that a department can act on.",
        "Actual harm or imminent danger. Every one needs a person to look at it.",
        "Serious by company policy or by impact.",
        "Stores with at least one operational complaint this week. This does not mean the store has a systemic problem.",
    ]
    cols = st.columns(6)
    order = [0, 1, 2, 3]
    for c, i in zip(cols, order):
        delta = f"{now[i] - before[i]:+,}" if before else None
        c.metric(labels[i], f"{now[i]:,}", delta=delta, delta_color="off", help=helps[i])
    cols[4].metric(
        "Emerging alerts", f"{len(alerts_in_scope)}",
        help="Statistically unusual growth at one store. Zero alerts does not mean zero serious complaints.",
    )
    cols[5].metric(labels[4], f"{now[4]}", help=helps[4])
    if before:
        st.caption("Changes compared with the previous week.")


LANG_NAMES = {"en": "English", "hi": "Hinglish", "ta": "Tamil", "mr": "Marathi"}
REASON_WORDS = {
    "System unsure about the category": "the system is not sure what kind of problem this is",
    "Mentions a safety or hygiene word but rated low": "it mentions safety or hygiene but was rated as minor",
    "No store named": "no store is named",
    "Several stores match": "it could be about more than one store",
    "Store matched from a misspelling": "the store name was misspelled",
    "Serious and not in English": "it is serious and not in English",
}


def _store_line(row) -> str:
    store = row["store_name"] if pd.notna(row.get("store_name")) else "Store not named"
    region = row.get("region")
    return f"{store}, {region}" if pd.notna(region) and region else str(store)


def message_item_html(row, *, open_: bool = False) -> str:
    """One message as a row you can open: summary on top, the full story underneath."""
    sev = str(row["severity"]).lower()
    channel = CHANNEL_LABELS.get(row["channel"], str(row["channel"]))
    lang = LANG_NAMES.get(row["lang"], str(row["lang"]))
    store = row["store_name"] if pd.notna(row.get("store_name")) else "Store not named"
    when = pd.Timestamp(row["created_at"])
    step = get_action_details(row["issue_type_id"], row["owner_function"], row["severity"])["step"]
    reasons = [REASON_WORDS.get(r.strip(), r.strip().lower()) for r in str(row.get("uncertainty_reasons") or "None").split(";")]
    reasons = [r for r in reasons if r and r != "none"]
    said = ", ".join(reasons[:-1]) + (" and " if len(reasons) > 1 else "") + reasons[-1] if reasons else ""
    note = f'<div class="k-note">A person should check this one, because {escape(said)}.</div>' if said else ""
    flags = ""
    if said:
        flags += kit_badge("Check this", "warning")
    if bool(row.get("has_human_correction", False)):
        flags += kit_badge("Corrected", "success")
    rating = f"<span>Rated {int(row['rating'])} of 5</span>" if pd.notna(row.get("rating")) else ""
    raw_store = row["store_id_original_raw"] if pd.notna(row.get("store_id_original_raw")) else "missing"
    tech = (
        f"<li>Reference <code>{escape(str(row['feedback_id']))}</code>, problem code <code>{escape(str(row['issue_type_id']))}</code></li>"
        f"<li>How sure the system is about the problem type: {row['issue_margin']:.2f} (below {_review_margin():.2f} counts as unsure)</li>"
        f"<li><b>Severity:</b> {escape(SEVERITY_LABELS.get(sev, sev))}, company minimum for this problem: {escape(str(row['policy_floor']))}</li>"
        f"<li>Clear action to take: {'yes' if int(row['actionable']) else 'no'}. {escape(str(row['escalation_reason']))}</li>"
        f"<li>Store <code>{escape(str(raw_store))}</code> in the data, matched {escape(STORE_METHOD_LABELS.get(row['store_method'], str(row['store_method'])))}"
        f"{'' if bool(row['evidence_ok']) else '; cannot support an official warning'}</li>"
    )
    if bool(row.get("has_human_correction", False)):
        tech += (f"<li>Corrected by a person to <code>{escape(str(row['human_issue_type_id']))}</code>, "
                 f"{escape(str(row['human_severity']).capitalize())}. Reason: {escape(str(row['human_correction_reason'] or 'none given'))}. "
                 "The official result is unchanged.</li>")
    return f"""<details class="k-ib k-sev-{sev}"{' open' if open_ else ''}>
        <summary>
            <div class="k-ib-main">
                <div class="k-ib-top">{urgency_badge(sev)}<b>{escape(str(row['issue_type']))}</b>{flags}</div>
                <p class="k-ib-text">{escape(str(row['text']))}</p>
                <div class="k-ib-meta"><span class="k-ib-store">{escape(str(store))}</span><span>{when:%d %b, %H:%M}</span><span>{escape(channel)}</span><span>{escape(lang)}</span>{rating}</div>
            </div>
            <span class="k-chev" aria-hidden="true"></span>
        </summary>
        <div class="k-ib-body">
            <div class="k-fields">{kit_field('Who fixes it', escape(str(row['owner_function'])))}{kit_field('What to do', escape(step))}</div>
            {note}
            <details class="k-tech"><summary>Technical details</summary><ul>{tech}</ul></details>
        </div>
    </details>"""


def _render_correction_form(shown: pd.DataFrame, tax: pd.DataFrame, *, key_prefix: str) -> None:
    with st.expander("Correct a message"):
        st.caption("If the system got a message wrong, fix it here. Your correction is kept separately and never changes the official results or the model.")
        ids = shown["feedback_id"].tolist()
        labels = {r.feedback_id: f"{str(r.text)[:70]}{'…' if len(str(r.text)) > 70 else ''} ({r.store_name if pd.notna(r.store_name) else 'store not named'})"
                  for r in shown.itertuples()}
        selected_id = st.selectbox("Which message?", ids, format_func=labels.get, key=f"{key_prefix}_select_fid")
        row = shown[shown["feedback_id"].eq(selected_id)].iloc[0]
        has_hc = bool(row.get("has_human_correction", False))
        db_path = active_db_path()
        issue_ids = tax["issue_type_id"].tolist()
        issue_names = dict(zip(tax["issue_type_id"], tax["issue_type"]))
        default_issue = row["human_issue_type_id"] if has_hc and pd.notna(row["human_issue_type_id"]) else row["issue_type_id"]
        default_sev = row["human_severity"] if has_hc and pd.notna(row["human_severity"]) else row["severity"]
        default_act = int(row["human_actionable"]) if has_hc and pd.notna(row["human_actionable"]) else int(row["actionable"])
        default_store = (str(row["human_store_id"]) if has_hc and pd.notna(row.get("human_store_id"))
                         else (str(row["store_id_resolved"]) if pd.notna(row["store_id_resolved"]) else ""))
        with st.form(f"{key_prefix}_hc_form_{selected_id}", border=False):
            a, b = st.columns(2)
            corr_issue = a.selectbox("Problem type", issue_ids, index=issue_ids.index(default_issue) if default_issue in issue_ids else 0,
                                     format_func=lambda code: issue_names.get(code, code))
            corr_sev = b.selectbox("How urgent", SEVERITIES, index=SEVERITIES.index(default_sev) if default_sev in SEVERITIES else 0,
                                   format_func=urgency_words)
            corr_act = a.selectbox("Clear action to take?", [1, 0], index=0 if default_act == 1 else 1,
                                   format_func=lambda v: "Yes" if v == 1 else "No")
            corr_store = b.text_input("Store ID (optional)", value=default_store)
            corr_reason = st.text_input("Correction reason", value=str(row.get("human_correction_reason", "") or ""),
                                        placeholder="For example: the message describes a child falling, so it is urgent")
            reviewer = st.text_input("Your name", value=str(row.get("human_reviewer", "") or "") or "Reviewer")
            save_col, clear_col = st.columns(2)
            save_hc = save_col.form_submit_button("Save human correction", type="primary", width="stretch")
            clear_hc = clear_col.form_submit_button("Clear correction", width="stretch", disabled=not has_hc)
            if save_hc:
                upsert_human_correction(
                    selected_id, official_issue_type_id=str(row["issue_type_id"]), official_severity=str(row["severity"]),
                    official_actionable=int(row["actionable"]), corrected_issue_type_id=corr_issue, corrected_severity=corr_sev,
                    corrected_actionable=corr_act, corrected_store_id=corr_store, correction_reason=corr_reason,
                    reviewer=reviewer, db_path=db_path,
                )
                st.rerun()
            if clear_hc:
                delete_human_correction(selected_id, reviewer=reviewer, db_path=db_path)
                st.rerun()


def render_messages(df: pd.DataFrame, tax: pd.DataFrame, *, key: str, allow_correction: bool = False,
                    page_size: int = 10, empty: str = "No messages here.") -> None:
    """Messages as an inbox: the most urgent first, ten to a page. Click one to open it."""
    if df.empty:
        st.info(empty)
        return
    df = df.sort_values(["severity", "created_at"], ascending=[True, False],
                        key=lambda s: s.map({"critical": 0, "high": 1, "medium": 2, "low": 3}) if s.name == "severity" else s)
    pages = (len(df) + page_size - 1) // page_size
    page = 1
    result_set = hashlib.sha256(pd.util.hash_pandas_object(df.feedback_id, index=False).values.tobytes()).digest()
    if result_set != st.session_state.get(f"{key}_result_set"):
        st.session_state[f"{key}_result_set"] = result_set
        st.session_state.pop(f"{key}_results_page", None)
    if st.session_state.get(f"{key}_results_page", 1) > pages:
        st.session_state.pop(f"{key}_results_page", None)
    head, pager, download = st.columns([3, 1, 1], vertical_alignment="bottom")
    head.markdown(f"**{_plural(len(df), 'message')}**" + (", most urgent first. Click one to open it." if len(df) > 1 else ". Click it to open it."))
    if pages > 1:
        page = pager.number_input(f"Page (of {pages:,})", 1, pages, key=f"{key}_results_page")
    download.download_button("Download", lambda: df.to_csv(index=False), file_name=f"messages_{key}.csv",
                             mime="text/csv", key=f"dl_{key}", icon=":material/download:", width="stretch")
    start = (page - 1) * page_size
    shown = df.iloc[start:start + page_size]
    items = "".join(message_item_html(r, open_=(i == 0 and start == 0)) for i, (_, r) in enumerate(shown.iterrows()))
    st.html(f'<div class="k-wrap"><div class="k-inbox">{items}</div></div>')
    if pages > 1:
        st.caption(f"Showing {start + 1:,} to {start + len(shown):,} of {len(df):,}. Change the page number above to see more.")
    if allow_correction:
        _render_correction_form(shown, tax, key_prefix=key)


TREND_SENTENCE = {"Rising": "More than last week", "Falling": "Fewer than last week",
                  "Steady": "About the same as last week", "No data": "New this week"}


def top_issue_table(top_tbl: pd.DataFrame, limit: int | None = None) -> None:
    """Problems this week as a ranked list, with plain words for urgency and trend."""
    t = top_tbl.head(limit) if limit else top_tbl
    rows = []
    for rank, r in enumerate(t.itertuples(), 1):
        trend, direction = trend_words(r.trend_pp)
        stores = f", {_plural(int(r.affected_stores), 'store')}" if int(r.affected_stores) > 1 else ""
        rows.append(f"""<div class="k-item"><span class="k-rank">{rank}</span>
            <div class="k-item-main"><b>{escape(str(r.issue_type))}</b>
                <p class="k-muted">{escape(str(r.owner_function))}: {escape(get_action_details(r.issue_type_id)['step'])}</p></div>
            <div class="k-item-side">{urgency_badge(r.severity)}
                <span class="k-count">{_plural(int(r.complaints), 'complaint')}{stores}</span>
                <span class="k-trend k-{direction}">{escape(TREND_SENTENCE.get(trend, trend))}</span></div></div>""")
    st.html('<div class="k-wrap"><div class="k-list">' + "".join(rows) + "</div></div>")


# ==============================================================================
# Overview
# ==============================================================================
def held_back_alarms(scoped: pd.DataFrame, week: pd.Timestamp) -> pd.DataFrame:
    """Store + issue pairs that passed the alarm line this week but raised no new alert."""
    art = active_artifacts_dir()
    trace = load_trace(art, _artifacts_cache_token(art))
    if trace.empty:
        return trace
    return trace[
        trace["week_start"].eq(pd.Timestamp(week).strftime("%Y-%m-%d"))
        & trace["store_id"].isin(set(scoped["store_id_resolved"].dropna().unique()))
        & trace["decision"].isin(["suppressed_repeat", "over_weekly_limit"])
    ]


def open_alert_week(date):
    st.session_state["report_week"] = pd.Timestamp(date)
    st.session_state["workspace_page"] = "Emerging issues"
    st.session_state["em_view"] = "This week"


def go_to_workspace(page, prefix):
    if prefix == "brief" and st.session_state.get("region_filter") == "All regions":
        chosen = st.session_state["reg_brief_picker"]
        st.session_state["region_filter"] = CHAIN_WIDE_OPTION if chosen == CHAIN_WIDE else chosen
    st.session_state["workspace_page"] = page


def weekly_priorities(scoped, cur, ff, week, tax, *, prefix, chain=False):
    top = summary(scoped, week, flags=ff)
    if chain and not top.empty:
        top = top[top.actionable_count.gt(0)]
    if top.empty:
        st.info("No eligible operational issues in this selection.")
    else:
        st.html(hero(scoped, cur, week, top.iloc[0]))

    work, alerts = st.columns(2)
    count = int(cur.severity.eq("critical").sum())
    work.button(f"See the {_plural(count, 'urgent message')}" if count else "No urgent messages", disabled=not count, icon=":material/priority_high:",
                key=f"{prefix}_critical", width="stretch", type="primary",
                on_click=open_critical, args=(prefix,))
    alerts.button(f"See the {_plural(len(ff), 'warning')}" if len(ff) else "See past warnings", icon=":material/campaign:",
                  key=f"{prefix}_alerts", width="stretch",
                  on_click=go_to_workspace, args=("Emerging issues", prefix))
    if top.empty:
        return
    st.subheader("Top problems this week", anchor=False)
    st.caption("Click a row to see what a customer wrote. The share change is in percentage points since last week.")
    st.html(ranked_list(top, cur))
    with st.expander("Read the messages about one problem"):
        issue = st.selectbox("Problem", top.issue_type_id.tolist(), key=f"{prefix}_drill_issue",
                             format_func=dict(zip(top.issue_type_id, top.issue_type)).get)
        render_messages(cur[cur.issue_type_id.eq(issue)], tax, key=f"{prefix}_ev")


def open_critical(prefix):
    go_to_workspace("Explore", prefix)
    clear_filters("exp")
    st.session_state.update(exp_view="Search feedback",
                            exp_scope_mode="Selected reporting week", exp_sev=["critical"])


def open_all_messages(prefix):
    go_to_workspace("Explore", prefix)
    clear_filters("exp")
    st.session_state.update(exp_view="Search feedback", exp_scope_mode="Selected reporting week")


def _plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def _change_words(now: int, before: int | None) -> tuple[str, str]:
    """Plain words for a week-on-week change, and whether it is worse, better or flat."""
    if before is None:
        return "No data for last week", "flat"
    if now == before:
        return "Same as last week", "flat"
    diff = abs(now - before)
    return (f"{diff:,} more than last week", "up") if now > before else (f"{diff:,} fewer than last week", "down")


def home_top_html(total: int, before: int | None, urgent: int, warnings: int, stores: int, scope: str, dates: str) -> str:
    """The first row: a dark summary card and three small number cards."""
    if urgent:
        status, tone = "Needs attention today", "red"
    elif warnings:
        status, tone = "Keep an eye on it", "amber"
    else:
        status, tone = "All calm", "green"
    if before is None:
        delta = '<span class="k-pill">No data for last week</span>'
    else:
        diff = total - before
        arrow = "▲" if diff > 0 else ("▼" if diff < 0 else "")
        delta = f'<span class="k-pill">{arrow} {abs(diff):,}</span><span class="k-dim">compared with last week</span>'
    def stat(icon, label, value, note, tone_cls=""):
        return f"""<div class="k-card k-stat {tone_cls}"><div class="k-stat-head"><span class="k-icon">{icon}</span>{escape(label)}</div>
            <div class="k-stat-value">{value}</div><p class="k-muted">{escape(note)}</p></div>"""
    return f"""<div class="k-wrap"><div class="k-bento">
        <div class="k-card k-dark k-hero">
            <div class="k-stat-head"><span class="k-dot k-{tone}"></span>{status}</div>
            <div class="k-hero-value">{total:,}<span> messages</span></div>
            <div class="k-hero-delta">{delta}</div>
            <p class="k-hero-scope">{escape(scope)}, {escape(dates)}</p>
        </div>
        {stat("!", "Urgent", f"{urgent:,}", "Someone could get hurt or sick. Deal with these today.", "k-alert" if urgent else "")}
        {stat("↗", "Warnings", f"{warnings:,}", "Stores where one problem is suddenly growing fast.")}
        {stat("⌂", "Stores with complaints", f"{stores:,}", "Stores with at least one complaint this week.")}
    </div></div>"""


def home_problem_rows_html(top: pd.DataFrame, prev: pd.DataFrame) -> str:
    prev_counts = prev[prev["is_operational"].astype(bool)]["issue_type_id"].value_counts() if not prev.empty else None
    rows = []
    for rank, row in enumerate(top.head(5).itertuples(), 1):
        before = None if prev_counts is None else int(prev_counts.get(row.issue_type_id, 0))
        change, direction = _change_words(int(row.complaints), before)
        step = get_action_details(row.issue_type_id, row.owner_function, row.severity)["step"]
        where = _plural(int(row.affected_stores), "store") if row.affected_stores else "no store named"
        rows.append(f"""<div class="k-item">
            <span class="k-rank">{rank}</span>
            <div class="k-item-main"><b>{escape(str(row.issue_type))}</b>
                <p class="k-muted">{escape(str(row.owner_function))}: {escape(step)}</p></div>
            <div class="k-item-side">{urgency_badge(row.severity)}
                <span class="k-count">{_plural(int(row.complaints), 'complaint')}, {escape(where)}</span>
                <span class="k-trend k-{direction}">{escape(change)}</span></div>
        </div>""")
    return '<div class="k-wrap"><div class="k-list">' + "".join(rows) + "</div></div>"


def home_insight_html(cur: pd.DataFrame, prev: pd.DataFrame, names: dict) -> str:
    now = cur[cur["is_operational"].astype(bool)]["issue_type_id"].value_counts()
    before = prev[prev["is_operational"].astype(bool)]["issue_type_id"].value_counts() if not prev.empty else pd.Series(dtype=int)
    change = now.sub(before, fill_value=0).sort_values(ascending=False)
    if prev.empty or change.empty or change.iloc[0] <= 0:
        text = "No problem grew compared with last week."
    else:
        code, diff = change.index[0], int(change.iloc[0])
        text = f"{names.get(code, code)} went up the most: {_plural(diff, 'complaint')} more than last week."
    return f"""<div class="k-wrap"><div class="k-card k-dark k-insight"><div class="k-stat-head"><span class="k-icon">✦</span>Biggest change</div>
        <p>{escape(text)}</p></div></div>"""


def home_latest_html(cur: pd.DataFrame) -> str:
    urgent = cur[cur["severity"].eq("critical")].sort_values("created_at", ascending=False).head(4)
    if urgent.empty:
        return '<div class="k-wrap"><p class="k-muted">No urgent messages this week.</p></div>'
    items = []
    for r in urgent.itertuples():
        text = str(r.text)
        text = text if len(text) <= 150 else text[:147].rsplit(" ", 1)[0] + "…"
        store = r.store_name if pd.notna(r.store_name) else "Store not named"
        items.append(f"""<div class="k-item"><div class="k-item-main"><b>{escape(str(r.issue_type))}</b>
            <p class="k-quote-sm">“{escape(text)}”</p></div>
            <div class="k-item-side"><span class="k-count">{escape(str(store))}</span><span class="k-dim2">{pd.Timestamp(r.created_at):%d %b, %H:%M}</span></div></div>""")
    return '<div class="k-wrap"><div class="k-list">' + "".join(items) + "</div></div>"


def home_where_html(cur: pd.DataFrame, region: str) -> str:
    ops = cur[cur["is_operational"].astype(bool)]
    by = "region" if region == "All regions" else "store_name"
    counts = ops[by].fillna("No store named" if by == "store_name" else "Online orders (no store)").value_counts().head(6)
    if counts.empty:
        return '<div class="k-wrap"><p class="k-muted">No complaints this week.</p></div>'
    peak = counts.iloc[0]
    bars = "".join(f"""<div class="k-bar-row"><span>{escape(str(name))}</span><b>{n:,}</b>
        <div class="k-bar"><i style="width:{100 * n / peak:.1f}%"></i></div></div>""" for name, n in counts.items())
    return f'<div class="k-wrap"><div class="k-bars">{bars}</div></div>'


def render_investigations(data, alerts, uid, *, expanded=True):
    if alerts.empty:
        return
    dataset = _artifacts_cache_token(active_artifacts_dir())
    ghost_ui.investigations(data, alerts, dataset, active_db_path(), uid=uid, expanded=expanded)


def page_home(scoped: pd.DataFrame, cur: pd.DataFrame, ff: pd.DataFrame, week: pd.Timestamp, region: str, tax: pd.DataFrame) -> None:
    prev = scoped[scoped["week_start"].eq(pd.Timestamp(week) - pd.Timedelta(days=7))]
    total, urgent, warnings = len(cur), int(cur["severity"].eq("critical").sum()), len(ff)
    stores = int(cur[cur["is_operational"].astype(bool)]["store_id_resolved"].nunique())
    week_end = pd.Timestamp(week) + pd.Timedelta(days=6)
    scope = "Online orders and messages that name no store" if region == CHAIN_WIDE_OPTION else (
        "Every region" if region == "All regions" else f"{region} region")
    st.html(home_top_html(total, len(prev) if not prev.empty else None, urgent, warnings, stores, scope,
                          f"{pd.Timestamp(week):%d %b} to {week_end:%d %b %Y}"))
    render_investigations(scoped, ff, "home")

    top = summary(scoped, week, flags=ff)
    if region == CHAIN_WIDE_OPTION and not top.empty:
        top = top[top.actionable_count.gt(0)]

    left, right = st.columns([2, 1], gap="medium")
    with left.container(border=True, key="home_fix"):
        st.subheader("Fix these first", anchor=False)
        st.caption("The problems that matter most this week: how serious, how often and how many stores.")
        if top.empty:
            st.info("Nothing needs fixing in this selection. Try another week or region at the top of the page.")
        else:
            st.html(home_problem_rows_html(top, prev))
            st.button(f"See all {len(top)} problems", key="home_fix_list", icon=":material/arrow_forward:",
                      on_click=go_to_workspace, args=("Action centre", "home"))
    with right:
        st.html(home_insight_html(cur, prev, dict(zip(tax.issue_type_id, tax.issue_type))))
        with st.container(border=True, key="home_quick"):
            st.subheader("Quick actions", anchor=False)
            a, b = st.columns(2)
            a.button(f"Urgent ({urgent})", key="home_critical", width="stretch", disabled=not urgent,
                     icon=":material/priority_high:", on_click=open_critical, args=("home",))
            b.button("Warnings", key="home_alerts", width="stretch", icon=":material/campaign:",
                     on_click=go_to_workspace, args=("Emerging issues", "home"))
            c, d = st.columns(2)
            c.button("Search messages", key="home_all", width="stretch", disabled=not total,
                     icon=":material/search:", on_click=open_all_messages, args=("home",))
            d.button("Weekly report", key="home_report", width="stretch", icon=":material/description:",
                     on_click=go_to_workspace, args=("Weekly reports", "home"))

    left, right = st.columns([2, 1], gap="medium")
    with left.container(border=True):
        st.subheader("Latest urgent messages", anchor=False)
        st.html(home_latest_html(cur))
    with right.container(border=True):
        st.subheader("Where the complaints are", anchor=False)
        st.html(home_where_html(cur, region))

    with st.expander("What do the words on this site mean?"):
        st.markdown(
            "- **Message**: anything a customer or staff member wrote: a review, an app rating, a call to the help line or a shift note.\n"
            "- **Complaint**: a message about something a store team can fix.\n"
            "- **Urgent**: someone could get hurt or sick, like expired food, pests or a wet floor. Deal with it today.\n"
            "- **Warning**: one store suddenly gets many more complaints about the same thing than it normally does.\n"
            "- **Region**: a group of stores. Messages that name no store, like most online orders, are under *Online orders (no store)*."
        )


def render_store_replay(scoped: pd.DataFrame, alerts_causal: pd.DataFrame, week: pd.Timestamp, region: str) -> None:
    st.caption("Follow one store week by week and watch a problem grow. One mention is one message about this problem.")
    render_replay(scoped, alerts_causal, week, region)
    history = alerts_causal[alerts_causal.store_id.isin(scoped.store_id_resolved.dropna())]
    if not history.empty:
        dates = sorted(history.as_of_week_start.unique())
        with st.expander("Open the messages behind a past warning"):
            selected = st.selectbox("Week of the warning", dates, format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"))
            st.button("Show the messages and who should act", on_click=open_alert_week, args=(selected,))


def render_compare_regions(scoped: pd.DataFrame, cur: pd.DataFrame, ff: pd.DataFrame, week: pd.Timestamp, region: str) -> None:
    prev = scoped[scoped["week_start"].eq(pd.Timestamp(week) - pd.Timedelta(days=7))]
    render_metrics(cur, ff, prev)
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Weekly trend")
        weekly = (
            scoped[scoped.week_start.le(week)].groupby("week_start", as_index=False)
            .agg(
                Feedback=("feedback_id", "size"),
                Actionable=("actionable", "sum"),
                High_Critical=("severity", lambda s: int(s.isin(["high", "critical"]).sum())),
            )
            .rename(columns={"High_Critical": "High / Critical"})
        )
        melted = weekly.melt(id_vars="week_start", var_name="Metric", value_name="Count")
        line = (
            alt.Chart(melted)
            .mark_line(point=True)
            .encode(
                x=alt.X("week_start:T", title="Week starting"),
                y=alt.Y("Count:Q", title="Records"),
                color=alt.Color("Metric:N", title=None, scale=alt.Scale(
                    domain=["Feedback", "Actionable", "High / Critical"], range=["#27272a", CHART_GREEN, "#b91c1c"])),
                tooltip=[alt.Tooltip("week_start:T", title="Week"), "Metric:N", "Count:Q"],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"week_start": [pd.Timestamp(week)]}))
            .mark_rule(color="#d97706", strokeDash=[4, 4], strokeWidth=2)
            .encode(x="week_start:T")
        )
        st.altair_chart(_style_chart(line + rule, height=280), width="stretch", theme=None,
                        alt="Line chart of weekly feedback, actionable complaints, and high or critical complaints.")
        st.caption("The dashed line marks the selected week.")

    with c_right:
        st.subheader("Severity by region")
        sev_reg = cur.assign(region=cur["region"].fillna(UNKNOWN_REGION)).groupby(["region", "severity"], as_index=False).size()
        if sev_reg.empty:
            st.info("No records in this selection.")
        else:
            sev_reg["severity_text"] = sev_reg["severity"].map(SEVERITY_LABELS)
            regions = sorted(r for r in sev_reg["region"].unique() if r != UNKNOWN_REGION)
            chart = (
                alt.Chart(sev_reg)
                .mark_bar()
                .encode(
                    y=alt.Y("region:N", title="", sort=regions + [UNKNOWN_REGION]),
                    x=alt.X("size:Q", title="Feedback records", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    order=alt.Order("severity_order:Q"),
                    tooltip=["region:N", alt.Tooltip("severity_text:N", title="Severity"), alt.Tooltip("size:Q", title="Records")],
                )
                .transform_calculate(
                    severity_order="datum.severity == 'critical' ? 0 : datum.severity == 'high' ? 1 : datum.severity == 'medium' ? 2 : 3"
                )
            )
            st.altair_chart(_style_chart(chart, height=280), width="stretch", theme=None,
                            alt="Stacked bar chart of feedback counts by region and severity, including records with no identified store.")
            unknown = int(cur["region"].isna().sum())
            st.caption(
                f"The bars add up to all {len(cur):,} records."
                + (f" {unknown:,} of them name no store, so they belong to no region." if unknown else "")
            )

    if region == "All regions":
        st.subheader("Regions side by side", anchor=False)
        reg_agg = aggregate(cur.dropna(subset=["region"]), ["region"])
        if reg_agg.empty:
            st.info("No regional comparison available for this week.")
        else:
            alert_regions = ff["region"].value_counts().to_dict() if not ff.empty else {}
            reg_agg = reg_agg.sort_values("high_or_critical", ascending=False)
            st.html(kit_table(
                ["Region", "Messages", "Complaints", "Share that are complaints", "Urgent or serious", "Warnings"],
                [[f"<b>{escape(str(r.region))}</b>", f"{int(r.total_feedback):,}", f"{int(r.operational_complaints):,}",
                  f"{r.complaint_rate_pct:.0f}%", f"{int(r.high_or_critical):,}", f"{int(alert_regions.get(r.region, 0))}"]
                 for r in reg_agg.itertuples()],
                numeric=(1, 2, 3, 4, 5)))


# ==============================================================================
# Emerging issues
# ==============================================================================
def render_detector_math(trace: pd.DataFrame, store_id: str, issue_type_id: str, week_str: str) -> None:
    """Expandable technical explanation built only from values the detector computed."""
    with st.expander("How the system decided (technical details)"):
        t = trace[trace["store_id"].eq(store_id) & trace["issue_type_id"].eq(issue_type_id) & trace["week_start"].eq(week_str)] if not trace.empty else trace
        if t.empty:
            st.info("This dataset was built by an older version. Process it again under Try it > Use different data to see the detector values.")
            return
        d = t.iloc[0]
        st.markdown(
            f"1. **History (up to 12 earlier weeks):** {d['history_complaints']} complaints of this type among "
            f"{d['history_feedback']} other feedback records at this store.\n"
            f"2. **This week:** {d['store_feedback']} feedback records at the store, {d['observed']} about this issue.\n"
            f"3. **Expected from the store's own history, blended with the chain average:** {d['expected_store_only']:.2f}\n"
            f"4. **Adjustment for wider trends:** ×{max(d['chain_factor'], d['region_factor']):.2f} "
            f"(chain ×{d['chain_factor']:.2f}, region ×{d['region_factor']:.2f}; the larger is used) → **{d['expected']:.2f} expected**"
        )
        signals = pd.DataFrame(
            [
                ("EWMA", "Gradual rise over several weeks", d["ewma"], d["ewma_threshold"]),
                ("CUSUM", "Persistent small excess adding up", d["cusum"], d["cusum_threshold"]),
                ("Single-week spike", "Sudden jump this week", d["spike"], d["spike_threshold"]),
            ],
            columns=["Signal", "What it looks for", "Value", "Alarm at"],
        )
        signals["Alarm?"] = np.where(signals["Value"] >= signals["Alarm at"], "Yes", "No")
        st.dataframe(signals.round(2), hide_index=True, width="stretch")
        rank = f" It ranked {int(d['rank_in_week'])} among this week's candidates." if d["rank_in_week"] else ""
        st.markdown(
            f"**Ranking score {d['score']:.2f}** (the strongest signal divided by its alarm level; 1.00 is the alarm line).{rank} "
            f"Reports came through {int(d['channels'])} channel(s).\n\n**Decision:** {d['decision_reason']}"
        )
        st.caption("The score ranks alerts. It is not a probability that the problem is real.")


def page_emerging(
    m: pd.DataFrame,
    scoped: pd.DataFrame,
    ff: pd.DataFrame,
    alerts_causal: pd.DataFrame,
    week: pd.Timestamp,
    tax: pd.DataFrame,
) -> None:
    st.caption(
        "A warning needs at least two messages behind it, and there are never more than three warnings in one week, so each one is worth a look."
    )
    scoped_ids = set(scoped["store_id_resolved"].dropna().unique())
    causal_scoped = alerts_causal[alerts_causal["store_id"].isin(scoped_ids)] if not alerts_causal.empty else alerts_causal
    art = active_artifacts_dir()
    trace = load_trace(art, _artifacts_cache_token(art))
    week_str = pd.Timestamp(week).strftime("%Y-%m-%d")

    st.subheader(f"Warnings for the week of {pd.Timestamp(week):%d %b %Y}", anchor=False)
    if ff.empty:
        st.info("No warnings this week. Urgent complaints are still listed under What to fix.")
    render_investigations(m, ff, "warnings")
    for r in ff.to_dict("records"):
        with st.container(border=True):
            st.subheader(f"{r['issue_type']} · {r['store_name']}", anchor=False)
            st.markdown(f"**{r['observed']:.0f} mentions** this week. Normally this store would get about **{r['expected']:.1f}**.")
            st.markdown(f"**Who fixes it:** {r.get('owner_function', 'Store Ops')}  \n**What to do:** {get_action_details(r['issue_type_id'])['step']}")
            st.caption(f"{r.get('region', '')} · First detected {pd.Timestamp(r['first_detected_week']):%d %b %Y}")
            render_detector_math(trace, r["store_id"], r["issue_type_id"], week_str)

    if not trace.empty:
        near = held_back_alarms(scoped, week)
        if not near.empty:
            with st.expander(f"Problems that are still high but already had a warning ({len(near)})", expanded=ff.empty):
                st.caption("These are also much higher than normal, but did not get a new warning this week. The reason is shown for each.")
                names = dict(zip(tax["issue_type_id"], tax["issue_type"]))
                st.html(kit_table(
                    ["Store", "Problem", "Complaints", "Normally", "Why no new warning"],
                    [[escape(str(r.store_name)), f"<b>{escape(str(names.get(r.issue_type_id, r.issue_type_id)))}</b>", f"{r.observed:.0f}",
                      f"{r.expected:.1f}", escape(str(r.decision_reason))] for r in near.itertuples()],
                    numeric=(2, 3)))

    # Causal Alert History up to selected reporting week (NEVER leaks future weeks)
    if causal_scoped.empty:
        st.info("There have been no warnings up to this week in this region.")
        return

    hist_table = causal_scoped.copy()
    hist_table["alert_key"] = [
        alert_item_key(r["as_of_week_start"], r["store_id"], r["issue_type_id"])
        for r in hist_table.to_dict("records")
    ]
    with st.expander(f"See all {_plural(len(hist_table), 'warning')} so far"):
        st.html(kit_table(
            ["Week", "Store", "Problem", "Complaints", "Normally", "Who fixes it"],
            [[f"{pd.Timestamp(r['as_of_week_start']):%d %b %Y}", escape(str(r["store_name"])), f"<b>{escape(str(r['issue_type']))}</b>",
              f"{r['observed']:.0f}", f"{r['expected']:.1f}", escape(str(r["owner_function"]))]
             for r in hist_table.sort_values("as_of_week_start", ascending=False).to_dict("records")],
            numeric=(3, 4)))

    # Causal Alert Inspector: strictly cuts off feedback at selected alert's as_of_week_start
    st.subheader("Look into a warning" if not ff.empty else "Past warnings", anchor=False)
    alert_records = hist_table.to_dict("records")
    default_idx = 0
    if not ff.empty:
        first_cur_key = alert_item_key(ff.iloc[0]["as_of_week_start"], ff.iloc[0]["store_id"], ff.iloc[0]["issue_type_id"])
        for i, rec in enumerate(alert_records):
            if rec["alert_key"] == first_cur_key:
                default_idx = i
                break

    selected_idx = st.selectbox(
        "Pick a warning",
        list(range(len(alert_records))),
        index=default_idx,
        format_func=lambda i: (
            f"{pd.Timestamp(alert_records[i]['as_of_week_start']):%d %b %Y}: {alert_records[i]['issue_type']} "
            f"at {alert_records[i]['store_name']}"
        ),
        key=f"em_select_alert_{week_str}",
    )
    sel_alert = alert_records[selected_idx]
    as_of_dt = pd.Timestamp(sel_alert["as_of_week_start"])
    causal_sunday = as_of_dt + pd.Timedelta(days=6)
    if as_of_dt != pd.Timestamp(week):
        render_investigations(m, hist_table.iloc[[selected_idx]], "history", expanded=False)

    st.caption(
        f"Shows only what was known on **{causal_sunday:%d %b %Y}**, the Sunday the warning was raised. Later messages are left out."
    )

    series = causal_alert_history(m, sel_alert["store_id"], sel_alert["issue_type_id"], sel_alert["as_of_week_start"])
    if not series.empty:
        bar = (
            alt.Chart(series)
            .mark_bar(color=CHART_GREEN, opacity=0.85)
            .encode(
                x=alt.X("week_start:T", title="Week starting"),
                y=alt.Y("complaints:Q", title="Complaints about this issue"),
                tooltip=[
                    alt.Tooltip("week_start:T", title="Week"),
                    alt.Tooltip("complaints:Q", title="Issue complaints"),
                    alt.Tooltip("store_feedback:Q", title="Store total feedback"),
                    alt.Tooltip("rate_pct:Q", title="Issue rate (%)", format=".1f"),
                ],
            )
        )
        tr = trace[trace["store_id"].eq(sel_alert["store_id"]) & trace["issue_type_id"].eq(sel_alert["issue_type_id"])
                   & trace["week_start"].le(sel_alert["as_of_week_start"])] if not trace.empty else trace
        if tr.empty:
            exp_line = (
                alt.Chart(pd.DataFrame({"expected": [float(sel_alert["expected"])]}))
                .mark_rule(color="#b91c1c", strokeDash=[4, 4], strokeWidth=2)
                .encode(y="expected:Q")
            )
        else:
            exp_line = (
                alt.Chart(tr.assign(week_start=pd.to_datetime(tr["week_start"])).dropna(subset=["expected"]))
                .mark_line(color="#b91c1c", strokeDash=[4, 4], strokeWidth=2, point=True)
                .encode(x="week_start:T", y="expected:Q", tooltip=[alt.Tooltip("week_start:T", title="Week"), alt.Tooltip("expected:Q", format=".2f")])
            )
        as_of_rule = (
            alt.Chart(pd.DataFrame({"week_start": [as_of_dt]}))
            .mark_rule(color="#d97706", strokeWidth=2)
            .encode(x="week_start:T")
        )
        st.altair_chart(
            _style_chart(bar + exp_line + as_of_rule, height=270, legend_bottom=False),
            width="stretch",
            theme=None,
            alt="Weekly store complaints for the selected issue up to the alert as-of week.",
        )
        st.caption("Bars: complaints received each week. Red dashed line: how many would be normal. Orange line: the week of the warning.")

    # Cited evidence records
    ev_ids = [x for x in str(sel_alert["evidence_feedback_ids"]).split(";") if x]
    ev_df = m[m["feedback_id"].isin(ev_ids) & (m["week_start"] <= as_of_dt)].copy()
    st.markdown(f"**The messages behind this warning** ({len(ev_df)} of {len(ev_ids)})")
    render_messages(ev_df, tax, key=f"em_drill_{sel_alert['store_id']}_{sel_alert['as_of_week_start']}")


# ==============================================================================
# Weekly reports
# ==============================================================================
def page_regional(m: pd.DataFrame, scoped: pd.DataFrame, cur: pd.DataFrame, ff: pd.DataFrame, week: pd.Timestamp, region: str, tax: pd.DataFrame) -> None:
    week_str = pd.Timestamp(week).strftime("%Y-%m-%d")
    active_art = active_artifacts_dir()
    ds_key = str(st.session_state.get("vos_dataset_key", "original"))

    reports = active_art / "reports"
    brief_region: str | None = region
    if region == CHAIN_WIDE_OPTION:
        brief_region = CHAIN_WIDE
    elif region == "All regions":
        choices = sorted(brief_scope(m).unique(), key=lambda x: (x == CHAIN_WIDE, x))
        if st.session_state.get("reg_brief_picker") not in choices:
            st.session_state["reg_brief_picker"] = choices[0]
        brief_region = st.columns([1, 1])[0].selectbox(
            "Which report?", choices, key="reg_brief_picker",
            format_func=lambda x: f"{CHAIN_WIDE}: Digital & Online Orders (no store)" if x == CHAIN_WIDE else x,
        )

    scoped = m[brief_scope(m).eq(brief_region)]
    cur = scoped[scoped.week_start.eq(week)]
    ff = ff[ff.store_id.isin(scoped.store_id_resolved.dropna())]
    st.caption(f"{brief_region}: {_plural(len(cur), 'message')}, {int(is_escalated(cur).sum()):,} need a manager.")
    weekly_priorities(scoped, cur, ff, week, tax, prefix="brief", chain=brief_region == CHAIN_WIDE)
    st.subheader("Download this week's report", anchor=False)
    if brief_region is not None:
        html_path = reports / f"{week_str}_{brief_region}.html"
        pdf_path = reports / f"{week_str}_{brief_region}.pdf"
        appendix = reports / "appendix" / f"{week_str}_{brief_region}_appendix"
        cols = st.columns(4)
        for col, path, label, mime in (
            (cols[0], pdf_path, "Brief (PDF)", "application/pdf"), (cols[1], html_path, "Brief (HTML)", "text/html"),
            (cols[2], appendix.with_suffix(".pdf"), "Appendix (PDF)", "application/pdf"), (cols[3], appendix.with_suffix(".html"), "Appendix (HTML)", "text/html"),
        ):
            if path.exists():
                col.download_button(
                    label, path.read_bytes(), file_name=path.name, mime=mime, key=f"dl_{ds_key}_{path.name}",
                    help="Every escalation and every watch-list record of this brief." if "Appendix" in label else None,
                )
            else:
                col.caption(f"{label} was not generated for this dataset.")

        if html_path.exists():
            with st.expander(f"Preview: {brief_region}", expanded=False):
                st.iframe(html_path.read_text(encoding="utf-8"), height=620)

    files = sorted(reports.glob(f"{week_str}_*.pdf")) + sorted((reports / "appendix").glob(f"{week_str}_*.pdf"))
    if files:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, str(f.relative_to(reports)))
        st.download_button(
            "Download every region's report (ZIP)", buf.getvalue(), icon=":material/folder_zip:",
            file_name=f"weekly_briefs_{week_str}.zip", mime="application/zip", key=f"dl_all_{ds_key}_{week_str}",
        )
    with st.expander(f"More numbers for {brief_region}"):
        render_metrics(cur, ff, scoped[scoped["week_start"].eq(pd.Timestamp(week) - pd.Timedelta(days=7))])

        # Connected Regional Charts
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Weekly feedback")
            reg_weekly = (
                scoped[scoped.week_start.le(week)].groupby("week_start", as_index=False)
                .agg(Feedback=("feedback_id", "size"), Actionable=("actionable", "sum"))
            )
            if not reg_weekly.empty:
                melted = reg_weekly.melt(id_vars="week_start", var_name="Metric", value_name="Count")
                line = (
                    alt.Chart(melted)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("week_start:T", title="Week starting"),
                        y=alt.Y("Count:Q", title="Records"),
                        color=alt.Color(
                            "Metric:N",
                            scale=alt.Scale(domain=["Feedback", "Actionable"], range=["#27272a", CHART_GREEN]),
                        ),
                        tooltip=[alt.Tooltip("week_start:T", title="Week"), "Metric:N", "Count:Q"],
                    )
                )
                rule = (
                    alt.Chart(pd.DataFrame({"week_start": [pd.Timestamp(week)]}))
                    .mark_rule(color="#d97706", strokeDash=[4, 4], strokeWidth=2)
                    .encode(x="week_start:T")
                )
                st.altair_chart(
                    _style_chart(line + rule, height=270),
                    width="stretch",
                    theme=None,
                    alt="Line chart of regional weekly total feedback versus actionable feedback.",
                )

        with c_right:
            st.subheader("Work by department")
            act_cur = cur[cur["actionable"].eq(1) | cur["severity"].isin(["high", "critical"])]
            dep_sev = act_cur.groupby(["owner_function", "severity"], as_index=False).size()
            if not dep_sev.empty:
                dep_sev["severity_text"] = dep_sev["severity"].map(SEVERITY_LABELS)
                bar = (
                    alt.Chart(dep_sev)
                    .mark_bar()
                    .encode(
                        y=alt.Y("owner_function:N", sort="-x", title=""),
                        x=alt.X("size:Q", title="Escalated / actionable records", stack="zero"),
                        color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                        tooltip=["owner_function:N", alt.Tooltip("severity_text:N", title="Severity"), alt.Tooltip("size:Q", title="Count")],
                    )
                )
                st.altair_chart(
                    _style_chart(bar, height=270, label_limit=180),
                    width="stretch",
                    theme=None,
                    alt="Stacked horizontal bar chart of department workload by severity.",
                )
            else:
                st.info("No actionable workload in this selection.")

        st.subheader("Every problem this week", anchor=False)
        top_tbl = summary(scoped, week, flags=ff)
        if not top_tbl.empty:
            top_issue_table(top_tbl)
        else:
            st.info("No operational issues in this selection.")

    with st.expander(f"Urgent messages in {brief_region}"):
        render_messages(cur[cur["severity"].eq("critical")], tax, key=f"reg_crit_{brief_region}_{week_str}",
                        empty="No urgent messages this week.")


# ==============================================================================
# Explore: one store
# ==============================================================================
def page_store(
    m: pd.DataFrame,
    scoped: pd.DataFrame,
    alerts_causal: pd.DataFrame,
    week: pd.Timestamp,
    tax: pd.DataFrame,
) -> None:
    stores = scoped[["store_id_resolved", "store_name"]].dropna().drop_duplicates().sort_values("store_name")
    if stores.empty:
        st.info("No store is named in this region. Choose another region at the top of the page.")
        return
    alert_stores = set(alerts_causal["store_id"].unique()) if not alerts_causal.empty else set()
    name_map = dict(zip(stores["store_id_resolved"], stores["store_name"]))
    pick_col, _ = st.columns([1, 1])
    sid = pick_col.selectbox("Which store?", stores["store_id_resolved"].tolist(), key="store_select",
                             format_func=lambda x: name_map[x] + ("  (has had a warning)" if x in alert_stores else ""))

    sm = scoped[scoped.store_id_resolved.eq(sid) & scoped.week_start.le(week)]
    if sm.empty:
        st.info("This store has no messages up to this week.")
        return
    s = sm.iloc[0]
    sm_week = sm[sm["week_start"].eq(week)]
    store_alerts = alerts_causal[alerts_causal["store_id"].eq(sid)] if not alerts_causal.empty else alerts_causal.copy()

    facts = [str(x) for x in (s.get("city"), s.get("region"), s.get("format")) if pd.notna(x)]
    if pd.notna(s.get("size_sqft")):
        facts.append(f"{s['size_sqft']:,.0f} sq ft")
    if pd.notna(s.get("avg_weekly_footfall")):
        facts.append(f"about {s['avg_weekly_footfall']:,.0f} visitors a week")
    st.html(f'<div class="k-wrap"><h2 class="k-title k-lg">{escape(str(s["store_name"]))}</h2>'
            f'<p class="k-muted">{escape(", ".join(facts))}</p></div>')

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Messages this week", f"{len(sm_week):,}")
    k2.metric("Urgent or serious", f"{int(sm_week['severity'].isin(['high', 'critical']).sum())}")
    op_rate = (100.0 * sm_week["is_operational"].mean()) if len(sm_week) else 0.0
    k3.metric("Share that are complaints", f"{op_rate:.0f}%")
    k4.metric("Warnings so far", f"{len(store_alerts)}",
              help=(f"First warning in the week of {pd.Timestamp(store_alerts['first_detected_week'].min()):%d %b %Y}."
                    if not store_alerts.empty else "This store has had no warning up to this week."))

    with st.container(border=True):
        st.subheader("Problems this week", anchor=False)
        store_flags = alerts_causal[alerts_causal["store_id"].isin(sm["store_id_resolved"])] if not alerts_causal.empty else alerts_causal
        top_tbl = summary(sm, week, flags=store_flags)
        if not top_tbl.empty:
            top_issue_table(top_tbl)
        else:
            st.info("No complaints for this store this week.")

    with st.container(border=True):
        st.subheader("Messages this week", anchor=False)
        render_messages(sm_week, tax, key="store_ev", empty="No messages for this store this week.")

    with st.expander("Watch this store week by week"):
        render_replay(m[m.region.eq(s["region"])], alerts_causal, week, str(s["store_name"]), focus_store=sid)
        reg_df = m[m.week_start.le(week)]
        if pd.notna(s["region"]):
            reg_df = reg_df[reg_df.region.eq(s["region"])]
        combined = pd.concat([
            sm.groupby("week_start", as_index=False).agg(rate_pct=("is_operational", lambda x: 100.0 * x.mean())).assign(Series=s["store_name"]),
            reg_df.groupby("week_start", as_index=False).agg(rate_pct=("is_operational", lambda x: 100.0 * x.mean())).assign(Series=f"{s['region']} average"),
        ], ignore_index=True)
        if not combined.empty:
            st.markdown("**How often messages are complaints, compared with the region**")
            line = alt.Chart(combined).mark_line(point=True).encode(
                x=alt.X("week_start:T", title="Week"),
                y=alt.Y("rate_pct:Q", title="Complaints (% of messages)"),
                color=alt.Color("Series:N", title=None, scale=alt.Scale(domain=[s["store_name"], f"{s['region']} average"], range=[CHART_GREEN, "#a1a1aa"])),
                tooltip=[alt.Tooltip("week_start:T", title="Week"), "Series:N", alt.Tooltip("rate_pct:Q", format=".1f")],
            )
            st.altair_chart(_style_chart(line, height=260), width="stretch", theme=None,
                            alt="Line chart comparing this store's share of complaints with the regional average.")


# ==============================================================================
# Action centre
# ==============================================================================
def problem_rows_html(groups: pd.DataFrame, start: int = 0) -> str:
    rows = []
    for i, r in enumerate(groups.itertuples(), start + 1):
        rows.append(f"""<div class="k-item"><span class="k-rank">{i}</span>
            <div class="k-item-main"><b>{escape(str(r.issue_type))}</b>
                <p class="k-muted">{escape(str(r.store_name or 'Store not named'))}. {escape(str(r.owner_function))}: {escape(get_action_details(r.issue_type_id)['step'])}</p></div>
            <div class="k-item-side">{urgency_badge(r.severity)}<span class="k-count">{_plural(int(r.reports), 'message')}</span></div></div>""")
    return '<div class="k-wrap"><div class="k-list">' + "".join(rows) + "</div></div>"


def page_problems(cur: pd.DataFrame, ff: pd.DataFrame, tax: pd.DataFrame) -> None:
    """Several messages about the same problem at one store are one row, most serious first."""
    groups = problem_groups(cur, ff)
    if not ff.empty:
        with st.container(border=True):
            st.subheader("Warnings that need someone in charge", anchor=False)
            st.caption("A store is suddenly getting many more complaints about one thing than usual.")
            st.html(kit_table(
                ["Store", "Problem", "Complaints", "Normally", "Who fixes it"],
                [[escape(str(r.store_name)), f"<b>{escape(str(r.issue_type))}</b>", f"{r.observed:.0f}", f"{r.expected:.1f}",
                  escape(str(r.owner_function))] for r in ff.itertuples()],
                numeric=(2, 3)))
    if groups.empty:
        st.info("Nothing needs fixing in this selection. Try another week or region at the top of the page.")
        return

    team_col, _ = st.columns([1, 2])
    dept = team_col.selectbox("Which team?", ["All departments"] + sorted(groups["owner_function"].unique()), key="act_group_dept",
                              format_func=lambda d: "Every team" if d == "All departments" else d)
    if dept != "All departments":
        groups = groups[groups["owner_function"].eq(dept)].reset_index(drop=True)

    k1, k2, k3 = st.columns(3)
    k1.metric("Problems to fix", f"{len(groups):,}", help="Messages about the same problem at one store within a week count once.")
    k2.metric("Fix today", f"{int(groups['severity'].eq('critical').sum()):,}", help="Someone could get hurt or sick.")
    k3.metric("Need a manager", f"{int(groups['escalated'].sum()):,}", help="The problem is clear and serious, so a manager should step in.")

    with st.container(border=True):
        st.subheader("Most urgent first", anchor=False)
        head, pager, download = st.columns([3, 1, 1], vertical_alignment="bottom")
        head.markdown(f"**{_plural(len(groups), 'problem')}**, each one a problem at one store.")
        per_page = 10
        pages = (len(groups) + per_page - 1) // per_page
        if st.session_state.get("act_group_page", 1) > pages:
            st.session_state.pop("act_group_page", None)
        page = pager.number_input(f"Page (of {pages:,})", 1, max(pages, 1), key="act_group_page") if pages > 1 else 1
        download.download_button("Download", groups.to_csv(index=False), file_name="problems.csv", mime="text/csv",
                                 key="dl_groups", icon=":material/download:", width="stretch")
        start = (page - 1) * per_page
        st.html(problem_rows_html(groups.iloc[start:start + per_page], start))
        if pages > 1:
            st.caption(f"Showing {start + 1:,} to {min(start + per_page, len(groups)):,} of {len(groups):,}. Change the page number above to see more.")

    with st.container(border=True):
        st.subheader("Read about one problem", anchor=False)
        pick = st.selectbox(
            "Pick a problem", range(len(groups)), key="act_group", label_visibility="collapsed",
            format_func=lambda i: f"{urgency_words(groups.at[i, 'severity'])}: {groups.at[i, 'issue_type']} at {groups.at[i, 'store_name'] or 'an unnamed store'}",
        )
        g = groups.loc[pick]
        sources = ", ".join(CHANNEL_LABELS.get(c, c) for c in g["channel_list"].split(";"))
        st.html(f"""<div class="k-wrap"><div class="k-badges">{urgency_badge(g['severity'])}{kit_badge(_plural(int(g['reports']), 'message'), 'outline')}</div>
            <h3 class="k-title">{escape(str(g['issue_type']))}</h3>
            <p class="k-muted">{escape(str(g['store_name'] or 'Store not named'))}. First message {g['first_seen']:%d %b at %H:%M}, from {escape(sources)}.</p>
            <div class="k-fields">{kit_field('Who fixes it', escape(str(g['owner_function'])))}{kit_field('What to do', escape(get_action_details(g['issue_type_id'])['step']))}</div></div>""")
        ids = g["feedback_ids"].split(";")
        render_messages(cur[cur["feedback_id"].isin(ids)], tax, key="act_grp_ev")


def page_action_centre(scoped: pd.DataFrame, cur: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    action_full = scoped[scoped["actionable"].eq(1) | is_serious(scoped)]
    action_cur = cur[cur["actionable"].eq(1) | is_serious(cur)]
    df = _render_filter_panel(action_cur, key_prefix="act", week=week, default_review="All", show_department=True,
                              allow_multi_week_scope=True, full_df=action_full)
    k1, k2, k3 = st.columns(3)
    k1.metric("Complaints", f"{len(df):,}", help="Messages with a clear action to take, plus every serious message.")
    k2.metric("Need a manager", f"{int(is_escalated(df).sum()):,}", help="Clear and serious (fix today or within a day).")
    k3.metric("Serious but unclear", f"{int(is_watch(df).sum()):,}", help="Serious, but it is not clear what to do. Someone should read them.")
    with st.container(border=True):
        render_messages(df, tax, key="act_ev", empty="No complaints match. Try clearing the filters.")


# ==============================================================================
# Action centre: needs review
# ==============================================================================
def page_needs_review(scoped: pd.DataFrame, cur: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    st.caption("The system was not sure about these. Read each one and correct it if the system got it wrong.")
    df = _render_filter_panel(cur, key_prefix="rev", week=week, default_review="Any review trigger", show_department=False,
                              allow_multi_week_scope=True, full_df=scoped)
    multi_hc = int(df["is_serious_multilingual"].sum()) if not df.empty else 0
    k1, k2, k3 = st.columns(3)
    k1.metric("To check", f"{len(df):,}")
    k2.metric("Not sure of the problem", f"{int(df['needs_review'].eq(1).sum()) if not df.empty else 0:,}")
    k3.metric("Not sure which store", f"{int(df['is_uncertain_store'].sum()) if not df.empty else 0:,}")
    if multi_hc > 0:
        langs = ", ".join(f"{LANG_NAMES.get(k, k)} {v}" for k, v in df[df["is_serious_multilingual"]]["lang"].value_counts().items())
        st.warning(f"**{_plural(multi_hc, 'serious message is', 'serious messages are')} not in English** ({langs}). "
                   "The system is weaker in Tamil and Marathi, so please read the original words.", icon=":material/translate:")
    with st.container(border=True):
        render_messages(df, tax, key="rev_ev", allow_correction=True, empty="Nothing to check. Try clearing the filters.")


# ==============================================================================
# Explore: search feedback
# ==============================================================================
def page_explorer(scoped: pd.DataFrame, cur: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    df = _render_filter_panel(cur, key_prefix="exp", week=week, default_review="All", show_department=True,
                              allow_multi_week_scope=True, full_df=scoped)
    with st.container(border=True):
        render_messages(df, tax, key="exp", empty="No matches. Try fewer words, choose All weeks or clear the filters. "
                                                  "The region chosen at the top still applies.")


# ==============================================================================
# Evaluation lab
# ==============================================================================
def page_method(total_rows: int | None = None) -> None:
    active_art = active_artifacts_dir()
    db_path = active_db_path()
    st.markdown(
        """
**Production model:** TF-IDF word (1–2 gram) + character (2–5 gram) + metadata features with linear SVMs and deterministic policy rules. Runs 100% offline on CPU.

**Why TF-IDF + linear SVM:** Embedding hybrids added very little (+0.004 on the official labels) and took far more CPU time.

**Measured results** are in the *Scores and precision* view. Their source files are in `FULL_CODE/docs/evidence/`.

**Known limits:**
- **Language tags** (`en`/`hi`/`ta`/`mr`) are estimates. Misspelled store names (`text_fuzzy`) never support an official alert.
- **Feedback is unverified.** One post does not prove a wider problem, but each actionable high or critical complaint is escalated on its own.

**Priority & separation of concerns:**
- Management priority (`100 * max_severity + 10 * ((mean_severity_rank - 1) / 3) + 15 * actionable_frac + min(15, 5 * ln(1 + complaints)) + min(15, rate_pct) + min(10, max(0, trend_pp)) + min(10, 2 * affected_stores) + (10 if emerging_alerts > 0 else 0) + min(10, 2.5 * evidence_count)` — bounded at `<95` extra points above `100 * max_severity` so severity bands strictly dominate) guides dashboard triage only and never alters `H_final` ranking or competition submissions.
- **Human corrections:** Optional human corrections are persisted separately in SQLite (`FULL_CODE/local_state/workflow.db` or dataset-scoped `workflow.db`). They **never** overwrite `submission/R5_predictions.csv`, `FULL_CODE/artifacts/feedback_enriched.csv`, or classifier training inputs.
        """
    )

    meta_path = active_art / "dataset_meta.json"
    audit_path = active_art / "build_audit.json"
    ds_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    audit_meta = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}

    ds_name = str(ds_meta.get("dataset_name") or st.session_state.get("vos_dataset_name", "Original competition dataset"))
    ds_key = str(ds_meta.get("dataset_key") or st.session_state.get("vos_dataset_key", "original"))
    ds_source = str(ds_meta.get("source_dir") or st.session_state.get("vos_source_dir", resolve_original_data_dir()))
    ds_hash = str(ds_meta.get("dataset_hash") or st.session_state.get("vos_dataset_hash", "") or "Built-in")
    ds_rows = ds_meta.get("rows", audit_meta.get("rows", total_rows))
    ds_build = ds_meta.get("build_seconds")
    if ds_build is None:
        ds_build = st.session_state.get("vos_build_seconds")
    if ds_build is None:
        ds_build = audit_meta.get("build_seconds")

    st.subheader("Active dataset metadata")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Active dataset", ds_name)
    d2.metric("Dataset rows", f"{int(ds_rows):,}" if ds_rows is not None else "N/A")
    d3.metric("Dataset hash", ds_hash)
    d4.metric("Build time", f"{float(ds_build):.2f}s" if ds_build is not None else "Pre-built")
    st.caption(
        f"**Dataset key:** `{ds_key}` · **Source directory:** `{ds_source}` · **Artifacts directory:** `{active_art}`"
    )

    st.subheader("Corrections made by people", anchor=False)
    ws = workflow_summary(db_path=db_path)
    c1, _ = st.columns([1, 3])
    c1.metric("Separate human annotations", ws["human_corrections"])

    hc_df = get_human_corrections(db_path=db_path)
    if not hc_df.empty:
        with st.expander(f"Recorded human corrections ({len(hc_df)}) — separate from official predictions"):
            st.dataframe(hc_df, hide_index=True, width="stretch")

    audit_df = get_audit_log(limit=50, db_path=db_path)
    if not audit_df.empty:
        with st.expander(f"Recent changes saved on this computer ({len(audit_df)})"):
            st.dataframe(audit_df, hide_index=True, width="stretch")

    st.subheader("Build and evaluation files")
    available = [
        name
        for name in ["dataset_meta.json", "build_audit.json", "verification.json", "score.json"]
        if (active_art / name).exists()
    ]
    if available:
        tabs = st.tabs(available)
        for tab, name in zip(tabs, available):
            with tab:
                st.json(json.loads((active_art / name).read_text(encoding="utf-8")))
    st.caption("Training-label evaluator figures are in-sample diagnostics, not held-out validation or hidden-test claims.")


def _candidate_dir_signature(data_dir: Path) -> str:
    """Fast filesystem signature over REQUIRED_FILES to avoid stale validation caches."""
    if not data_dir.is_dir():
        return "missing_dir"
    parts = [str(data_dir.resolve())]
    for name in REQUIRED_FILES:
        p = data_dir / name
        if p.is_file():
            st_stat = p.stat()
            parts.append(f"{name}:{st_stat.st_mtime_ns}:{st_stat.st_size}")
        else:
            parts.append(f"{name}:missing")
    return "|".join(parts)


def _render_dataset_manager() -> None:
    """Render Dataset Manager expander to validate, process, switch, and reset datasets."""
    with st.container():
        active_art = active_artifacts_dir()
        active_name = str(st.session_state.get("vos_dataset_name", "Original competition dataset"))
        active_key = str(st.session_state.get("vos_dataset_key", "original"))
        active_src = str(st.session_state.get("vos_source_dir", resolve_original_data_dir()))
        active_hash = str(st.session_state.get("vos_dataset_hash", ""))
        build_secs = st.session_state.get("vos_build_seconds")
        build_txt = f"{float(build_secs):.2f}s" if build_secs is not None else "Pre-built artifacts"
        hash_txt = f"`{active_hash}`" if active_hash else "built-in"

        st.caption("Switching datasets uses the saved model and keeps your original data and submission files intact.")
        with st.expander("Active dataset details"):
            st.markdown(f"**{active_name}** · {build_txt}")
            st.caption(f"Source · `{active_src}`  \nFingerprint · {hash_txt}")

        done = [d for d in list_processed_datasets() if d.get("dataset_key") != active_key]
        if done:
            o1, o2 = st.columns([3, 1], vertical_alignment="bottom")
            pick = o1.selectbox(
                "Switch to a dataset processed earlier", range(len(done)), key="dm_open_pick",
                format_func=lambda i: f"{done[i]['dataset_name']} · {done[i]['rows']:,} records · {done[i]['created_at']}",
            )
            if o2.button("Open", key="dm_open_btn"):
                _activate_dataset(done[pick])

        source = st.selectbox(
            "Dataset source",
            ["Original competition dataset", "Alternative local directory", "Upload dataset ZIP"],
            key="dm_dataset_source",
        )

        candidate_dir: Path | None = None
        default_ds_name = "Original competition dataset"
        zip_error: str | None = None

        if source == "Original competition dataset":
            candidate_dir = resolve_original_data_dir()
            default_ds_name = "Original competition dataset"
            st.caption(f"Resolved original dataset folder: `{candidate_dir}`")
        elif source == "Alternative local directory":
            raw_dir = st.text_input(
                "Local dataset directory path",
                key="dm_local_dir",
                placeholder="/path/to/dataset_folder",
            ).strip()
            if raw_dir:
                candidate_dir = Path(raw_dir).expanduser()
                default_ds_name = candidate_dir.name or "Alternative dataset"
            else:
                st.caption("Enter the path to a folder containing the 5 required dataset CSV files.")
        else:
            uploaded = st.file_uploader("Upload dataset ZIP", type=["zip"], key="dm_zip_uploader")
            if uploaded is not None:
                zip_bytes = uploaded.getvalue()
                zip_sha = hashlib.sha256(zip_bytes).hexdigest()
                zip_cache = st.session_state.get("vos_zip_cache")
                if (
                    isinstance(zip_cache, dict)
                    and zip_cache.get("name") == uploaded.name
                    and zip_cache.get("sha256") == zip_sha
                    and zip_cache.get("dir")
                    and Path(str(zip_cache["dir"])).is_dir()
                ):
                    candidate_dir = Path(str(zip_cache["dir"]))
                else:
                    try:
                        extracted_dir = extract_dataset_zip(zip_bytes, uploaded.name)
                        st.session_state["vos_zip_cache"] = {
                            "name": uploaded.name,
                            "sha256": zip_sha,
                            "dir": str(extracted_dir),
                        }
                        candidate_dir = extracted_dir
                    except Exception as exc:
                        st.session_state.pop("vos_zip_cache", None)
                        zip_error = f"ZIP extraction failed: {exc}"
                if candidate_dir is not None:
                    default_ds_name = Path(uploaded.name).stem or "Uploaded dataset"
                    st.caption(f"Extracted ZIP folder: `{candidate_dir}`")

        if zip_error:
            st.error(zip_error)

        custom_name = st.text_input(
            "Dataset name (optional)",
            value="",
            placeholder=default_ds_name,
            key="dm_dataset_name",
        ).strip()
        dataset_name = custom_name or default_ds_name

        # Determine cached or automatic validation for candidate_dir
        validation: dict | None = None
        cache_sig = _candidate_dir_signature(candidate_dir) if candidate_dir is not None else ""
        cached_val = st.session_state.get("vos_dm_validation_cache")
        if (
            candidate_dir is not None
            and isinstance(cached_val, dict)
            and cached_val.get("sig") == cache_sig
        ):
            validation = cached_val.get("result")
        elif candidate_dir is not None and source != "Original competition dataset":
            validation = validate_dataset_dir(candidate_dir)
            st.session_state["vos_dm_validation_cache"] = {
                "sig": cache_sig,
                "result": validation,
            }

        b_col1, b_col2, b_col3 = st.columns(3)
        preview_clicked = b_col1.button(
            "Preview & validate dataset",
            key="dm_preview_btn",
            disabled=(candidate_dir is None),
        )
        if preview_clicked and candidate_dir is not None:
            validation = validate_dataset_dir(candidate_dir)
            st.session_state["vos_dm_validation_cache"] = {
                "sig": _candidate_dir_signature(candidate_dir),
                "result": validation,
            }

        can_process = candidate_dir is not None and (
            validation["ok"]
            if validation is not None
            else (source == "Original competition dataset" and candidate_dir.is_dir())
        )
        process_clicked = b_col2.button(
            "Process Dataset",
            key="dm_process_btn",
            disabled=not can_process,
        )
        reset_clicked = b_col3.button(
            "Reset to original dataset",
            key="dm_reset_btn",
        )

        if reset_clicked:
            _reset_to_original_dataset()

        if process_clicked and candidate_dir is not None:
            progress_bar = st.progress(0.0, text="Validating and starting dataset build...")

            def _on_progress(fraction: float, message: str) -> None:
                progress_bar.progress(min(max(float(fraction), 0.0), 1.0), text=str(message))

            try:
                result = process_dataset(
                    candidate_dir,
                    dataset_name=dataset_name,
                    is_original=(source == "Original competition dataset"),
                    progress_cb=_on_progress,
                )
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Dataset processing failed: {exc}")
            else:
                st.session_state["investigate_new_dataset"] = True
                _activate_dataset(result)

        if validation is not None:
            if validation["ok"]:
                st.success(f"Validation passed (`{validation['dataset_hash']}`) — ready to process.")
            else:
                for err in validation.get("errors", []):
                    st.error(err)
            for warn in validation.get("warnings", []):
                st.warning(warn)

            summary_info = validation.get("summary") or {}
            if summary_info:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Preview rows", f"{int(summary_info.get('rows', 0)):,}")
                m2.metric("Preview stores", f"{int(summary_info.get('stores', 0)):,}")
                m3.metric("Preview weeks", f"{int(summary_info.get('weeks', 0)):,}")
                m4.metric("Preview labels", f"{int(summary_info.get('label_rows', 0)):,}")
                d_min = summary_info.get("date_min") or "N/A"
                d_max = summary_info.get("date_max") or "N/A"
                m5.markdown(f"**Preview dates**  \n{d_min} to  \n{d_max}")

            files_info = validation.get("files") or []
            if files_info:
                st.markdown("**Required files status**")
                st.dataframe(pd.DataFrame(files_info), hide_index=True, width="stretch")

            preview_df = validation.get("preview")
            if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
                st.markdown("**Feedback preview (first 5 rows)**")
                st.dataframe(preview_df, hide_index=True, width="stretch")


def _active_source_dir() -> Path:
    return Path(str(st.session_state.get("vos_source_dir") or resolve_original_data_dir()))


def render_complaint_tester(key: str) -> None:
    """Classify one typed complaint with the saved model."""
    src = _active_source_dir()
    if not (src / "store_master.csv").is_file():
        st.error(f"The dataset folder is no longer available: {src}. Choose another dataset first.")
        return
    stores = pd.read_csv(src / "store_master.csv", dtype={"store_id": str}).sort_values("store_name")
    names = dict(zip(stores["store_id"], stores["store_name"]))
    with st.form(f"{key}_form"):
        text = st.text_area("Complaint", key=f"{key}_text", height=110,
                            placeholder="English, Hinglish, Tamil or Marathi in English letters. Example: freezer band hai, ice cream melt ho gaya")
        c1, c2, c3 = st.columns(3)
        channel = c1.selectbox("Where it came from", CHANNELS, format_func=lambda c: CHANNEL_LABELS.get(c, c), key=f"{key}_channel")
        store = c2.selectbox("Store", [None, *names], format_func=lambda i: "Not given (look for it in the text)" if i is None else names[i], key=f"{key}_store")
        rating = c3.selectbox("Star rating", [None, 1, 2, 3, 4, 5], format_func=lambda r: "Not given" if r is None else str(r), key=f"{key}_rating")
        if st.form_submit_button("Classify complaint", type="primary"):
            try:
                st.session_state[key] = {"text": text, "result": classify_one(text, src, channel=channel, store_id=store, rating=rating)}
            except ValueError as exc:
                st.session_state.pop(key, None)
                st.error(str(exc))
    saved = st.session_state.get(key)
    if not saved:
        return
    r, why = saved["result"], saved["result"]["explanation"]
    with st.container(border=True):
        st.markdown(f"#### {escape(r['issue_type_name'])} &nbsp; {severity_badge_html(r['severity'])}", unsafe_allow_html=True)
        for col, (label, value) in zip(st.columns(4), [
            ("Department", r["owner_function"]),
            ("Actionable", "Yes" if int(r["actionable"]) else "No"),
            ("Store", r["store_name"] if pd.notna(r["store_name"]) else "Not identified"),
            ("Needs human review", "Yes" if r["review_required"] else "No"),
        ]):
            col.markdown(f"{label}  \n**{value}**")
        if r["severity"] == "critical":
            st.error("**Escalate today.** One critical complaint needs a person to check it, even though a single complaint can never raise an emerging alert.")
        st.markdown(f"**Suggested next step:** {r['recommended_action']}")
        st.info(saved["text"])
        st.markdown(f"**Why this severity:** {why['severity_reason']}\n\n**Why {'actionable' if int(r['actionable']) else 'not actionable'}:** {why['actionable_reason']}")
        if r["review_reason"]:
            st.warning(f"**Check this one:** {r['review_reason']}.")
        with st.expander("How the model decided (technical details)"):
            st.markdown(f"**Words that pushed it towards this category:** {', '.join(why['influential_words']) or 'none; it relied on spelling patterns and context'}")
            st.dataframe(pd.DataFrame(why["candidates"]).rename(columns={"issue_type_id": "Code", "issue_type": "Closest categories", "score": "Model score"}),
                         hide_index=True, width="stretch")
            st.caption(f"Gap between the two best: {r['issue_margin']:.2f} (below {_review_margin():.2f} asks for review). Scores are not probabilities. "
                       f"Estimated language: {LANG_LABELS.get(r['lang'], r['lang'])}.")


def render_batch_classifier() -> None:
    """Classify a CSV of new feedback without touching the active dataset."""
    st.markdown("Upload a CSV with a **text** column. `feedback_id`, `channel`, `created_at`, `store_id` and `rating` are optional. "
                "The results are shown here only and are not added to the dashboard.")
    up = st.file_uploader("New feedback (CSV)", type=["csv"], key="ws_batch_file")
    if up is not None:
        raw = up.getvalue()
        sig = (hashlib.sha256(raw).hexdigest(), str(_active_source_dir()))
        if st.session_state.get("ws_batch", {}).get("sig") != sig:
            st.session_state.pop("ws_batch", None)
            try:
                with st.spinner("Classifying with the saved model..."):
                    st.session_state["ws_batch"] = {"sig": sig, "result": classify_table(read_feedback_csv(raw), _active_source_dir())}
            except (ValueError, FileNotFoundError) as exc:
                st.error(str(exc))
                return
    saved = st.session_state.get("ws_batch")
    if up is None or not saved:
        return
    res = saved["result"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Classified", f"{len(res):,}")
    k2.metric("Actionable", f"{int(res['actionable'].sum()):,}")
    k3.metric("High / Critical", f"{int(res['severity'].isin(['high', 'critical']).sum()):,}")
    k4.metric("Needs human review", f"{int(res['review_required'].sum()):,}")
    show = res.assign(severity=res["severity"].map(SEVERITY_LABELS), actionable=np.where(res["actionable"].eq(1), "Yes", "No"),
                      store_name=res["store_name"].fillna("Not identified"))
    st.dataframe(show[["text", "issue_type_name", "severity", "actionable", "store_name", "owner_function", "review_reason", "recommended_action"]].head(500).rename(columns={
        "text": "Feedback", "issue_type_name": "Issue", "severity": "Severity", "actionable": "Actionable", "store_name": "Store",
        "owner_function": "Department", "review_reason": "Review because", "recommended_action": "Suggested next step"}), hide_index=True, width="stretch")
    if len(res) > 500:
        st.caption(f"Showing the first 500 of {len(res):,} rows. The download has all of them.")
    st.download_button("Download results (CSV)", res.to_csv(index=False), file_name="classified_feedback.csv", mime="text/csv", key="dl_ws_batch")


def page_workspace() -> None:
    view = view_picker(["Test a complaint", "Classify a file", "Switch dataset"], "ws_view")
    if view == "Test a complaint":
        render_complaint_tester("ws_one")
    elif view == "Classify a file":
        render_batch_classifier()
    else:
        _render_dataset_manager()


def render_detector_runner(m: pd.DataFrame, alerts_all: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    """Run the official detect.py on the active dataset and compare with the dashboard."""
    src = _active_source_dir()
    st.markdown("Check for unusual increases at individual stores across **all regions**. The detector uses feedback through Sunday.")
    first, last = m["week_start"].min(), m["week_start"].max() + pd.Timedelta(days=6)
    date_key = f"lab_as_of_{pd.Timestamp(week):%Y%m%d}"
    picker, example = st.columns([3, 2], vertical_alignment="bottom")
    if date_key not in st.session_state:
        st.session_state[date_key] = pd.Timestamp(week).date()
    if not alerts_all.empty:
        sample = pd.to_datetime(alerts_all.as_of_week_start).min().date()
        if example.button(f"Try an alert week · {sample:%d %b}", key="lab_example"):
            st.session_state[date_key] = sample
    as_of = picker.date_input("Pick any day in the week",
                              min_value=first.date(), max_value=last.date(), key=date_key)
    if as_of is None:
        st.session_state.pop("lab_run", None)
        st.info("Choose a date to run the detector.")
        return
    monday = pd.Timestamp(as_of) - pd.Timedelta(days=as_of.weekday())
    sunday = monday + pd.Timedelta(days=6)
    st.caption(f"Checking {monday:%d %b} – {sunday:%d %b %Y}")
    signature = (str(src), _candidate_dir_signature(src), as_of, pd.Timestamp(week))
    if st.session_state.get("lab_run", {}).get("signature") != signature:
        st.session_state.pop("lab_run", None)
    if st.button("Run official detector", type="primary", key="lab_run_btn"):
        st.session_state.pop("lab_run", None)
        with st.spinner("Classifying feedback and checking each store for unusual growth…", show_time=True):
            try:
                st.session_state["lab_run"] = {"signature": signature, **run_detector(src, as_of)}
            except OSError as exc:
                st.error(f"Could not run the detector. {exc}")
    run = st.session_state.get("lab_run")
    if not run:
        with st.expander("Run from the command line"):
            st.code(official_command(src / "feedback.csv", str(as_of), "flags.csv"), language="bash")
        return
    if not run["ok"]:
        st.error("The detector failed. Check the log and the active dataset before retrying.")
    else:
        saved = alerts_all[alerts_all.as_of_week_start.eq(f"{monday:%Y-%m-%d}")]
        if same_flags(saved, run["flags"]):
            st.success("Matches the dashboard exactly. Alerts, confidence and evidence agree.")
        else:
            st.error("Results differ from the saved dashboard. Process the data again under Try it > Use different data.")
        left, right = st.columns(2)
        left.metric("Alerts raised", str(len(run["flags"])))
        right.metric("Run time", f"{run['seconds']:.1f} s")
        if run["flags"].empty:
            st.info("Run complete. No store met the alert rules this week. Individual complaints can still need action.")
    with st.expander("Program log", expanded=not run["ok"]):
        st.code(run["command"], language="bash")
        st.code(run["log"] or "(no output)", language=None)
    if not run["ok"]:
        return
    if not run["flags"].empty and same_flags(saved, run["flags"]):
        render_investigations(m, saved, "lab")
    by_id = m.set_index("feedback_id")
    names = dict(zip(tax["issue_type_id"], tax["issue_type"]))
    for f in run["flags"].to_dict("records"):
        ids = [i for i in str(f["evidence_feedback_ids"]).split(";") if i in by_id.index]
        ev = by_id.loc[ids].reset_index()
        st.markdown(f"**{names.get(f['issue_type_id'], f['issue_type_id'])} — {ev['store_name'].iloc[0] if len(ev) else f['store_id']}**")
        st.caption(f"{len(ev)} supporting entries · Detector score {f['confidence']:.3f} (ranking only)")
        st.dataframe(ev[["feedback_id", "created_at", "channel", "text"]], hide_index=True, width="stretch")
    st.download_button("Download flags (CSV)", run["csv"], file_name=f"flags_{monday:%Y-%m-%d}.csv", mime="text/csv", key="dl_lab_flags")


def render_scores() -> None:
    """Responsibility view. Every number is read from a committed evidence file; nothing is typed in here."""
    val, oof, sim, safety = (load_evidence(n) for n in ("validation", "score_oof", "detector_simulation", "safety_word_audit"))
    path = ART / "score.json"
    sc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    st.caption("Original competition data · Public labels and simulations only. The hidden-test score is unknown.")
    left, right = st.columns(2)
    left.metric("Classification on held-out weeks", f"{val['classification_score']:.3f}",
                help="Weeks 11–13 were excluded from training for this measurement.")
    right.metric("Serious cases identified", f"{val['severity']['caught_as_high_or_critical']} of {val['severity']['true_high_or_critical']}",
                 help="High or critical cases identified as high or critical in the held-out weeks.")

    st.subheader("Escalation precision")
    st.info(precision_statement())
    with st.expander("Compare validation methods and escalation rules"):
        vp = val["precision_statement"]
        rows = [("Held-out weeks 11-13", val["n"], vp), ("Out-of-fold, weeks 1-13", oof["labelled_rows"], oof["precision_statement"])]
        if sc:
            rows.append(("In-sample, not a generalisation estimate", sc["n_scored"], sc["precision_statement"]))
        st.dataframe(pd.DataFrame([{
            "Test": name, "Labelled records": n,
            "Marked actionable": p["escalated_records"], "Truly actionable": f"{100 * p['escalated_truly_actionable']:.1f}%",
            "Actionable and high/critical": p["escalated_high_or_critical"], "Truly actionable ": f"{100 * p['escalated_high_or_critical_truly_actionable']:.1f}%",
            "High/critical caught": f"{100 * p['recall_of_true_high_or_critical']:.1f}%",
        } for name, n, p in rows]), hide_index=True, width="stretch")
        sev = val["severity"]
        st.markdown(
            f"On held-out weeks the model rated {sev['caught_as_high_or_critical']} of {sev['true_high_or_critical']} truly high or critical records as high or critical, "
            f"and {sev['caught_as_critical']} of {sev['true_critical']} critical ones as critical. The rest were missed."
        )
        if sc:
            st.markdown(f"**Flag precision:** {sc['flag_precision']:.2f} of {sc['n_flags_valid']} valid alerts in weeks 1-13 match the one public incident. The others are not known to be wrong or right.")
        st.markdown(f"**Escalation rule.** {escalation_rule()}")

    st.subheader("Results by language")
    st.dataframe(pd.DataFrame([{
        "Language": v["name"], "Labelled records": v["n"], "Classification score": f"{v['classification_score']:.3f}",
        "95% range": f"{v['ci95'][0]:.3f} to {v['ci95'][1]:.3f}", "Issue type correct": f"{100 * v['issue_accuracy']:.1f}%",
        "High/critical caught": f"{v['high_or_critical_caught']} of {v['high_or_critical']}",
    } for v in val["language"].values()]), hide_index=True, width="stretch")
    st.warning(
        "Tamil and Marathi are weaker, and their samples are small, so these figures are uncertain. "
        "Serious complaints that are not in English always go to a person for review."
    )

    st.subheader("Official evaluator on the public labels")
    cols = st.columns(2)
    cols[0].metric("Primary score, out-of-fold", f"{oof['primary_score']:.3f}", help="Each record was predicted by a model that had not seen it.")
    if sc:
        cols[1].metric("Primary score, in-sample", f"{sc['primary_score']:.3f}", help="Not a generalisation estimate: the model was trained on these labels.")
    st.markdown(
        f"Out-of-fold classification is {oof['classification_score']:.3f}. The lead score, {oof['lead_score']:.3f} in both, comes from one public incident found 1 week before the naive detector."
    )
    st.dataframe(pd.DataFrame([(k, f"{v:.3f}") for k, v in {**val["folds"], "average": val["fold_mean"]}.items()], columns=["Train on earlier weeks, test on later weeks", "Classification score"]), hide_index=True, width="stretch")

    st.subheader("Emerging-issue detector in simulations")
    d = sim["current_classifier"]["all_1440_worlds"]
    st.dataframe(pd.DataFrame([
        ("Planted incidents found", f"{100 * d['detection_coverage']:.0f}%"), ("Lead score", f"{d['lead_score']:.3f}"),
        ("False alerts per week when nothing happened", f"{d['false_alerts_per_week_without_incidents']:.1f}"),
        *((f"Found in {k} stores", f"{100 * v:.0f}%") for k, v in d["coverage_by_store_format"].items()),
    ], columns=[f"{d['worlds']:,} simulated worlds", "Result"]), hide_index=True, width="stretch")

    st.subheader("Known weak spots")
    f = safety["official_labels_out_of_fold"]
    st.markdown(
        "- **Large Hyper stores** need a bigger rise before an alert.\n"
        f"- **A safety word is not proof.** Of {f['rows_found']} labelled records that mention one but were rated low or medium, {f['truly_high_or_critical']} were truly serious. They go to Needs review.\n"
        "- **Feedback is unverified.** An alert is a reason to check, not proof."
    )


def render_run_yourself() -> None:
    src = _active_source_dir()
    weeks = pd.read_csv(src / "week_calendar.csv")["week_start"].astype(str).str[:10].tolist() if (src / "week_calendar.csv").is_file() else []
    last = weeks[-1] if weeks else "YYYY-MM-DD"
    st.markdown("The detector does not need this website. Open a terminal in the project folder.")
    st.markdown("**One week**")
    st.code(official_command(src / "feedback.csv", last, "week.csv"), language="bash")
    st.markdown("**All 13 scored weeks** (about three minutes; one file per week in `flags/`)")
    loop = official_command(src / "feedback.csv", "$w", "flags/$w.csv")
    st.code(f"for w in {' '.join(weeks[-13:])}; do {loop}; done", language="bash")
    st.markdown("**Official evaluator on the public labels**")
    st.code("python FULL_CODE/evaluate.py --submission submission/R5_predictions.csv --truth data/feedback_labels_train.csv", language="bash")
    st.markdown(
        "Put the judges' files together in one folder: `feedback.csv`, `store_master.csv`, `issue_taxonomy.csv`, `week_calendar.csv` "
        "and `feedback_labels_train.csv`. The detector reads them from the folder that contains `feedback.csv`. No internet is needed."
    )


def page_lab(m: pd.DataFrame, alerts_all: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    views = ["Run the detector", "Ghost Manager", "Test a complaint", "Scores and precision", "Run it yourself", "Method and records"]
    view = view_picker(views, "lab_view")
    if view == views[0]:
        render_detector_runner(m, alerts_all, week, tax)
    elif view == "Ghost Manager":
        ghost_ui.demo()
    elif view == "Test a complaint":
        render_complaint_tester("ws_one")
    elif view == "Scores and precision":
        render_scores()
    elif view == "Run it yourself":
        render_run_yourself()
    else:
        page_method(total_rows=len(m))


# ==============================================================================
# Ask Zenvo: questions in plain words, answered by an online AI (Gemini by default) from the local data
# ==============================================================================
ASK_EXAMPLES = [
    "What should I fix first this week?",
    "What is going wrong at Saffron Express Baner?",
    "Which region has the most urgent complaints?",
    "Are hygiene complaints getting worse?",
]
ASK_ERRORS = {
    "not_set_up": "Ask Zenvo is not connected to an AI on this computer yet. Whoever set up the website should "
                  "create a free key at aistudio.google.com and paste it after `GEMINI_API_KEY=` in the private "
                  "file `FULL_CODE/.env`, then ask again.",
    "bad_key": "The AI service refused the key on this computer. Check the `GEMINI_API_KEY` line in the private "
               "file `FULL_CODE/.env`: it must be copied exactly and not deleted in Google AI Studio.",
    "no_internet": "Ask Zenvo needs the internet and could not reach the AI service. Check the connection and try "
                   "again. The rest of the website still works without the internet.",
    "busy": "Too many questions in the last minute. Wait a minute and ask again.",
    "limit": "The free limit of questions for today is used up. It resets tomorrow. Saved answers to questions "
             "asked before still work.",
    "refused": "The AI would not answer that. Try asking about stores, problems, warnings or messages.",
    "failed": "Something went wrong while asking the AI. Try again.",
}
ASK_SENT_TO = {"Gemini": "Google (Gemini)", "Claude": "Anthropic (Claude)"}
SPEAKER_SVG = ('<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
               'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 5 6 9H2v6h4l5 4V5z"/>'
               '<path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/></svg>')


def _speech_text(text: str) -> str:
    """The answer without markdown marks, for reading aloud."""
    text = re.sub(r"[*_`#>]+", "", text)
    return re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)


def read_aloud_html(text: str) -> str:
    """A button that reads the answer with the browser's own voice. Pressing it again stops."""
    words = escape(json.dumps(_speech_text(text)), quote=True)
    script = ("var s=window.speechSynthesis;if(!s){this.textContent='Your browser cannot read aloud';return;}"
              "if(s.speaking){s.cancel();return;}"
              f"var u=new SpeechSynthesisUtterance({words});var vs=s.getVoices();"
              "var v=vs.find(function(x){return x.localService&&x.lang==='en-IN'})||"
              "vs.find(function(x){return x.localService&&x.lang.indexOf('en')===0});"
              "if(v){u.voice=v;}s.speak(u);")
    return f'<button type="button" class="k-speak" onclick="{script}">{SPEAKER_SVG}<span>Read aloud</span></button>'


def _ask_reply(turn: dict, m: pd.DataFrame, tax: pd.DataFrame, i: int) -> None:
    if turn.get("error"):
        st.warning(ASK_ERRORS.get(turn["error"], ASK_ERRORS["failed"]), icon=":material/cloud_off:")
        return
    st.markdown(turn["text"])
    st.html(read_aloud_html(turn["text"]), unsafe_allow_javascript=True)
    if turn.get("note"):
        st.caption(turn["note"])
    elif turn.get("saved"):
        st.caption("Same question as before, so the saved answer is shown.")
    ids = turn.get("evidence") or []
    if not ids:
        return
    found = m[m["feedback_id"].isin(ids)].set_index("feedback_id").loc[[x for x in ids if x in set(m["feedback_id"])]].reset_index()
    if found.empty:
        return
    st.caption(f"The answer comes from {_plural(len(found), 'customer message')}. The most urgent:")
    top = found.assign(rank=found["severity"].map({"critical": 0, "high": 1, "medium": 2, "low": 3})).sort_values("rank").head(3)
    st.html('<div class="k-wrap"><div class="k-inbox">' + "".join(message_item_html(r) for _, r in top.iterrows()) + "</div></div>")
    if len(found) > len(top):
        with st.expander(f"See all {len(found):,} messages"):
            render_messages(found, tax, key=f"ask_ev_{i}")


def _ask_pick(question: str) -> None:
    st.session_state["ask_pending"] = question


def _ask_clear() -> None:
    st.session_state["ask_history"] = []


def page_ask(m: pd.DataFrame, alerts_all: pd.DataFrame, week: pd.Timestamp, region: str, tax: pd.DataFrame) -> None:
    history = st.session_state.setdefault("ask_history", [])
    typed = st.chat_input("Ask about a store, a problem or a warning", key="ask_input")
    question = (typed or st.session_state.pop("ask_pending", None) or "").strip()

    if not history and not question:
        st.html(
            '<div class="k-wrap"><div class="k-card k-ask-intro"><b>Ask in your own words.</b>'
            '<p class="k-muted">Zenvo looks the answer up in the customer messages, then shows you the messages it used, '
            "so you can check it. It answers for the region and week chosen at the top unless you name others.</p></div></div>"
        )
        st.caption("Try one of these:")
        cols = st.columns(2)
        for n, example in enumerate(ASK_EXAMPLES):
            cols[n % 2].button(example, key=f"ask_example_{n}", width="stretch", on_click=_ask_pick, args=(example,),
                               icon=":material/chat_bubble:")

    for i, turn in enumerate(history):
        with st.chat_message(turn["role"], avatar=":material/person:" if turn["role"] == "user" else ":material/forum:"):
            if turn["role"] == "user":
                st.markdown(turn["text"])
            else:
                _ask_reply(turn, m, tax, i)

    if question:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)
        earlier = []                            # the last six answered questions, so follow-ups make sense
        for asked, answered in zip(history[0::2], history[1::2]):
            if not answered.get("error"):
                earlier += [{"role": "user", "content": asked["text"]}, {"role": "assistant", "content": answered["text"]}]
        earlier = earlier[-12:]
        data_id = str(pd.util.hash_pandas_object(
            m[["feedback_id", "issue_type_id", "severity", "store_id_resolved"]], index=False).sum())
        ctx = AskContext(m=m, alerts=alerts_all, week=pd.Timestamp(week), region=region, data_id=data_id)
        with st.chat_message("assistant", avatar=":material/forum:"):
            with st.spinner("Looking through the messages..."):
                reply = ask_zenvo(question, earlier, ctx, providers=st.session_state.get("ask_providers"))
            turn = {"role": "assistant", "text": reply.text, "evidence": reply.evidence, "error": reply.error,
                    "note": reply.note, "saved": reply.saved}
            _ask_reply(turn, m, tax, len(history) + 1)
        history.extend([{"role": "user", "text": question}, turn])

    if history:
        st.button("Start a new chat", key="ask_clear", on_click=_ask_clear, icon=":material/refresh:")
    chain = st.session_state.get("ask_providers")
    chain = available_providers() if chain is None else chain
    online = [ASK_SENT_TO[p.name] for p in chain if p.name in ASK_SENT_TO]
    if online:
        st.caption(f"Questions, and the counts and customer messages needed to answer them, are sent to {online[0]} "
                   "online. Everything else on this website stays on this computer.")
    elif chain:
        st.caption("Answers come from an AI running on this computer. Nothing is sent online.")


def _render_first_run(active_art: Path) -> None:
    """Shown when a dataset has not been processed on this computer yet (for example after unzipping the project)."""
    st.title("Zenvo · Voice of Store")
    if active_art.resolve() != ART.resolve():
        st.error(f"The processed files for this dataset are missing: {active_art}")
        if st.button("Reset to original dataset", key="missing_art_reset_btn"):
            _reset_to_original_dataset()
        return
    src = resolve_original_data_dir()
    missing = [f for f in REQUIRED_FILES if not (src / f).is_file()]
    if missing:
        st.warning(f"Put the official CSV files in the folder `{BASE.parent / 'data'}`, then reload this page. Missing: {', '.join(missing)}")
        return
    st.info("The dataset has not been processed on this computer yet. This takes about a minute and needs no internet.")
    if st.button("Process the original dataset", type="primary", key="first_build_btn"):
        bar = st.progress(0.0, text="Starting...")
        build(src, ART, write_submission=False, progress_cb=lambda f, msg: bar.progress(min(max(f, 0.0), 1.0), text=msg))
        st.session_state["investigate_new_dataset"] = True
        st.rerun()


# ==============================================================================
# App entrypoint
# ==============================================================================
BRAND_HTML = (
    '<div class="z-brand"><svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">'
    '<path fill="currentColor" d="M3 3H31L22 12H0ZM11 14H24L11 27H0ZM17 24H31L26 29H12Z"/></svg>'
    '<div><b>Zenvo</b><span>Reads every customer message and shows each store what to fix first.</span></div></div>'
)


def _week_label(x, alert_counts: dict) -> str:
    start = pd.Timestamp(x)
    end = start + pd.Timedelta(days=6)
    n = alert_counts.get(start.strftime("%Y-%m-%d"), 0)
    dates = f"{start:%d %b} to {end:%d %b %Y}" if start.month != end.month or start.year != end.year else f"{start:%d}–{end:%d %b %Y}"
    return dates + (f"  ({_plural(n, 'warning')})" if n else "")


def main() -> None:
    st.set_page_config(page_title="Zenvo · Voice of Store", page_icon="◈", layout="wide", initial_sidebar_state="collapsed")
    _init_dataset_state()
    style = (BASE / "ui" / "theme.css").read_text(encoding="utf-8")
    style += ghost_ui.CSS.read_text(encoding="utf-8")
    st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)

    active_art = active_artifacts_dir()
    if not (active_art / "feedback_enriched.csv").exists():
        _render_first_run(active_art)
        st.stop()

    m_base, alerts_all, tax = load_artifacts(active_art, _artifacts_cache_token(active_art))
    if st.session_state.pop("investigate_new_dataset", False):
        from voice.ghost_jobs import schedule
        revision = _artifacts_cache_token(active_art)
        for alert in alerts_all.sort_values("as_of_week_start", ascending=False).to_dict("records"):
            schedule(m_base, alert, revision, active_db_path())
    m = attach_local_state(m_base, db_path=active_db_path())

    # ---- Header: what this site is, and the two choices that apply to every page ----
    alert_counts_by_week = (
        alerts_all["as_of_week_start"].value_counts().to_dict() if not alerts_all.empty else {}
    )
    weeks_sorted = sorted(m["week_start"].unique(), reverse=True)
    if st.session_state.get("report_week") is not None and st.session_state.report_week not in weeks_sorted:
        del st.session_state["report_week"]
    regions = ["All regions"] + sorted(m["region"].dropna().unique().tolist()) + ([CHAIN_WIDE_OPTION] if m["region"].isna().any() else [])
    if st.session_state.get("region_filter") not in (None, *regions):
        del st.session_state["region_filter"]

    with st.container(key="z_header"):
        brand, pick_region, pick_week = st.columns([2.2, 1, 1], vertical_alignment="bottom")
        brand.html(BRAND_HTML)
        region = pick_region.selectbox(
            "Which region?", regions, key="region_filter",
            format_func=lambda r: "Every region" if r == "All regions" else ("Online orders (no store)" if r == CHAIN_WIDE_OPTION else r),
        )
        week = pick_week.selectbox(
            "Which week?", weeks_sorted, key="report_week",
            format_func=lambda x: _week_label(x, alert_counts_by_week),
        )

    page = st.radio(
        "Pages", PAGES, key="workspace_page", horizontal=True, label_visibility="collapsed",
        format_func=lambda p: f"{PAGE_ICONS[p]} {PAGE_LABELS[p]}",
    )

    scoped = m if region == "All regions" else m[m["region"].isna()] if region == CHAIN_WIDE_OPTION else m[m["region"].eq(region)]
    cur = scoped[scoped["week_start"].eq(week)]
    alerts_causal = causal_alerts_up_to(alerts_all, week)
    ff = alerts_causal[
        alerts_causal["as_of_week_start"].eq(pd.Timestamp(week).strftime("%Y-%m-%d"))
        & alerts_causal["store_id"].isin(scoped["store_id_resolved"].dropna().unique())
    ]
    week_end = pd.Timestamp(week) + pd.Timedelta(days=6)

    active_name = str(st.session_state.get("vos_dataset_name", "Original competition dataset"))
    active_key = str(st.session_state.get("vos_dataset_key", "original"))
    if active_key != "original" or active_art.resolve() != ART.resolve():
        note, reset = st.columns([4, 1], vertical_alignment="center")
        note.warning(f"You are looking at different data: **{active_name}**. Every page uses it until you go back.", icon=":material/swap_horiz:")
        if reset.button("Reset to original dataset", key="sidebar_reset_original_btn", width="stretch"):
            _reset_to_original_dataset()

    # ---- Page title and one plain sentence about the page ----
    if page != "Overview":
        st.title(PAGE_LABELS[page], anchor=False)
        filtering = (page == "Explore" and st.session_state.get("exp_view") == "Search feedback") or (
            page == "Action centre" and st.session_state.get("act_view", "Incidents") != "Incidents")
        if page in ("Data workspace", "Evaluation lab", "Weekly reports"):
            scope_line = f"Week of {pd.Timestamp(week):%d %b} – {week_end:%d %b %Y}." if page == "Weekly reports" else ""
        elif filtering:
            scope_line = f"{region}. Choose how far back to search below."
        else:
            scope_line = f"{region}, {pd.Timestamp(week):%d %b} – {week_end:%d %b %Y}, {len(cur):,} messages."
        st.caption(f"{PAGE_HELP[page]} {scope_line}".strip())

    if page == "Overview":
        page_home(scoped, cur, ff, week, region, tax)
    elif page == "Ask":
        page_ask(m, alerts_all, week, region, tax)
    elif page == "Action centre":
        view = view_picker(["Incidents", "All complaints", "Needs review"], "act_view")
        if view == "Incidents":
            render_investigations(m, ff, "fix", expanded=False)
            page_problems(cur, ff, tax)
        elif view == "All complaints":
            page_action_centre(scoped, cur, week, tax)
        else:
            page_needs_review(scoped, cur, week, tax)
    elif page == "Emerging issues":
        view = view_picker(["This week", "Store replay"], "em_view")
        if view == "This week":
            page_emerging(m, scoped, ff, alerts_causal, week, tax)
        else:
            render_store_replay(scoped, alerts_causal, week, region)
    elif page == "Explore":
        view = view_picker(["One store", "Search feedback"], "exp_view")
        if view == "One store":
            page_store(m, scoped, alerts_causal, week, tax)
        else:
            page_explorer(scoped, cur, week, tax)
    elif page == "Weekly reports":
        view = view_picker(["Brief", "Compare regions"], "rep_view")
        if view == "Brief":
            page_regional(m, scoped, cur, ff, week, region, tax)
        else:
            render_compare_regions(scoped, cur, ff, week, region)
    elif page == "Data workspace":
        page_workspace()
    else:
        page_lab(m, alerts_all, week, tax)

    # ---- Footer: which data is loaded and what has been saved on this computer ----
    ws = workflow_summary(db_path=active_db_path())
    build_secs = st.session_state.get("vos_build_seconds")
    build_line = f" Build time: {float(build_secs):.2f}s." if build_secs is not None else ""
    st.divider()
    st.caption(
        f"Data: {active_name}.{build_line} Corrections saved on this computer: {ws['human_corrections']}. Ask Zenvo and Ghost Manager can use online AI. Ghost Manager shares counts, topic labels and anonymous evidence references with Gemini when configured."
    )


if __name__ == "__main__":
    main()
