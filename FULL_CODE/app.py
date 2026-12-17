"""Voice of Store — Management Intelligence Dashboard.

Run from the project root:
    streamlit run FULL_CODE/app.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from voice.actions import STEPS
from voice.backend import aggregate, summary
from voice.datasets import (
    REQUIRED_FILES,
    extract_dataset_zip,
    original_artifacts_dir,
    process_dataset,
    resolve_original_data_dir,
    validate_dataset_dir,
)
from voice.workflow import (
    SEVERITIES,
    STATUS_LABELS,
    WORKFLOW_STATUSES,
    alert_item_key,
    attach_local_state,
    dataset_db_path,
    delete_human_correction,
    feedback_item_key,
    get_audit_log,
    get_human_corrections,
    get_workflow_status,
    get_workflow_statuses,
    upsert_human_correction,
    upsert_workflow_status,
    workflow_summary,
)

ART = BASE / "artifacts"

_CACHE_TOKEN_FILES = (
    "feedback_enriched.csv",
    "alerts_detailed.csv",
    "taxonomy.csv",
    "build_audit.json",
    "dataset_meta.json",
)
_WIDGET_PREFIXES_TO_CLEAR = (
    "exec_ev_",
    "em_ev_",
    "em_drill_",
    "reg_crit_",
    "store_ev_",
    "act_",
    "rev_",
    "exp_",
    "dl_",
)
_WIDGET_KEYS_TO_CLEAR = (
    "reg_brief_picker",
    "store_select",
    "exec_drill_issue",
    "em_select_alert",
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

PAGES = [
    "Executive overview",
    "Emerging intelligence",
    "Regional intelligence",
    "Store intelligence",
    "Department action centre",
    "Needs Review",
    "Feedback explorer",
    "Evaluation & transparency",
]

SEVERITY_ORDER = ["critical", "high", "medium", "low"]
SEVERITY_COLORS = {
    "critical": "#b91c1c",
    "high": "#d97706",
    "medium": "#2563eb",
    "low": "#475569",
}
SEVERITY_BG = {
    "critical": "#fef2f2",
    "high": "#fffbeb",
    "medium": "#eff6ff",
    "low": "#f1f5f9",
}
SEVERITY_LABELS = {
    "critical": "CRITICAL",
    "high": "HIGH",
    "medium": "MEDIUM",
    "low": "LOW",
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
    "Low issue margin (<0.539)",
    "Uncertain store",
    "Serious multilingual (non-en high/critical)",
    "Has human correction",
    "No review flag",
]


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
        "labelColor": "#123b4a",
        "titleColor": "#123b4a",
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
            labelColor="#334e5c",
            titleColor="#123b4a",
            gridColor="#e2e8f0",
            domainColor="#cbd5e1",
            tickColor="#cbd5e1",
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

    _append(df["needs_review"].eq(1), "Low issue margin")
    _append(df["store_method"].eq("unresolved"), "Unresolved store")
    _append(df["store_method"].eq("ambiguous"), "Ambiguous store")
    _append(df["store_method"].eq("text_fuzzy"), "Fuzzy store match")
    _append(df["is_serious_multilingual"], "Serious multilingual (non-en high/critical)")
    return pd.Series(np.where(reasons == "", "None", reasons), index=df.index)


def _compute_escalation_reasons(df: pd.DataFrame) -> pd.Series:
    sev = df["severity"].astype(str)
    floor = df["policy_floor"].fillna("low").astype(str)
    preason = df["policy_reason"].fillna("").astype(str).str.strip()
    has_reason = preason.ne("")
    owner = df["owner_function"].fillna("None").astype(str)

    crit_with_policy = "Critical escalation (policy floor: " + floor + " — " + preason + "; harm/impact trigger)"
    crit_no_policy = "Critical escalation (harm or imminent danger trigger)"
    high_with_policy = "High-severity escalation (policy floor: " + floor + " — " + preason + ")"
    high_no_policy = "High-severity operational escalation"
    med_with_policy = "Medium-severity escalation (policy floor: " + floor + " — " + preason + ")"
    actionable_txt = "Actionable operational complaint (routable to " + owner + ")"

    res = np.where(
        sev.eq("critical"),
        np.where(has_reason, crit_with_policy, crit_no_policy),
        np.where(
            sev.eq("high"),
            np.where(has_reason, high_with_policy, high_no_policy),
            np.where(
                sev.eq("medium") & has_reason,
                med_with_policy,
                np.where(df["actionable"].eq(1), actionable_txt, "Non-actionable / non-issue"),
            ),
        ),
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
    elif review_filter == "Low issue margin (<0.539)":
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
        mask &= (
            out["text"].fillna("").str.contains(q, case=False, regex=False)
            | out["feedback_id"].fillna("").str.contains(q, case=False, regex=False)
        )

    return out[mask].copy()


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
    """Render complete, responsive filter controls and return the filtered DataFrame."""
    base_source = df
    week_start_d = pd.Timestamp(week).date()
    week_end_d = (pd.Timestamp(week) + pd.Timedelta(days=6)).date()
    if allow_multi_week_scope and full_df is not None:
        c_scope, c_dates = st.columns([1.2, 2.0])
        scope_mode = c_scope.radio(
            "Date scope",
            ["Selected reporting week", "Custom date range"],
            horizontal=True,
            key=f"{key_prefix}_scope_mode",
        )
        if not full_df.empty:
            full_min_d = full_df["created_at"].min().date()
            full_max_d = full_df["created_at"].max().date()
        else:
            full_min_d, full_max_d = week_start_d, week_end_d

        if scope_mode == "Custom date range":
            base_source = full_df
            default_range = (full_min_d, full_max_d)
        else:
            default_range = (week_start_d, week_end_d)

        min_bound = min(full_min_d, week_start_d)
        max_bound = max(full_max_d, week_end_d)
        date_sel = c_dates.date_input(
            "Date range (created_at)",
            value=default_range,
            min_value=min_bound,
            max_value=max_bound,
            key=f"{key_prefix}_date_range",
        )
    else:
        date_sel = st.date_input(
            "Date range (created_at)",
            value=(week_start_d, week_end_d),
            min_value=week_start_d,
            max_value=week_end_d,
            key=f"{key_prefix}_date_range",
        )

    if isinstance(date_sel, (tuple, list)) and len(date_sel) == 2:
        start_date, end_date = date_sel[0], date_sel[1]
    elif isinstance(date_sel, (tuple, list)) and len(date_sel) == 1:
        start_date = end_date = date_sel[0]
    else:
        start_date = end_date = date_sel

    with st.expander("Filters (store, issue, severity, actionability, channel, language, review, workflow)", expanded=True):
        r1 = st.columns(4)
        search_query = r1[0].text_input(
            "Search original text or feedback ID",
            key=f"{key_prefix}_search",
            placeholder="e.g. freezer, FB-..., Kothrud",
        )
        store_opts = ["All stores"]
        if base_source["store_id_resolved"].isna().any():
            store_opts.append("Unresolved / Unknown store")
        store_opts.extend(sorted(base_source["store_name"].dropna().unique().tolist()))
        store_filter = r1[1].selectbox("Store", store_opts, key=f"{key_prefix}_store")

        if show_department:
            dept_opts = ["All"] + sorted(base_source["owner_function"].dropna().unique().tolist())
            department_filter = r1[2].selectbox("Owning department", dept_opts, key=f"{key_prefix}_dept")
        else:
            department_filter = "All"
            actionability_filter = r1[2].selectbox(
                "Actionability",
                ["All", "Actionable (1)", "Not actionable (0)"],
                key=f"{key_prefix}_act",
            )

        review_idx = REVIEW_FILTER_OPTIONS.index(default_review) if default_review in REVIEW_FILTER_OPTIONS else 0
        review_filter = r1[3].selectbox(
            "Review / Uncertainty",
            REVIEW_FILTER_OPTIONS,
            index=review_idx,
            key=f"{key_prefix}_review",
        )

        r2 = st.columns(4)
        issue_opts = sorted(base_source["issue_type"].dropna().unique().tolist())
        issue_filter = r2[0].multiselect("Issue type", issue_opts, key=f"{key_prefix}_issue")
        sev_opts = [s for s in SEVERITY_ORDER if s in set(base_source["severity"].dropna())]
        severity_filter = r2[1].multiselect(
            "Severity",
            sev_opts,
            format_func=lambda s: SEVERITY_LABELS.get(s, s.upper()),
            key=f"{key_prefix}_sev",
        )
        channel_opts = sorted(base_source["channel"].dropna().unique().tolist())
        channel_filter = r2[2].multiselect(
            "Channel",
            channel_opts,
            format_func=lambda c: CHANNEL_LABELS.get(c, c),
            key=f"{key_prefix}_chan",
        )
        lang_opts = sorted(base_source["lang"].dropna().unique().tolist())
        lang_filter = r2[3].multiselect(
            "Language (estimated)",
            lang_opts,
            format_func=lambda l: LANG_LABELS.get(l, l),
            key=f"{key_prefix}_lang",
        )

        r3 = st.columns(4)
        if show_department:
            actionability_filter = r3[0].selectbox(
                "Actionability",
                ["All", "Actionable (1)", "Not actionable (0)"],
                key=f"{key_prefix}_act",
            )
            wf_col = r3[1]
        else:
            wf_col = r3[0]
        wf_opts = ["All"] + [STATUS_LABELS[s] for s in ("unassigned", *WORKFLOW_STATUSES)]
        workflow_filter = wf_col.selectbox("Workflow status", wf_opts, key=f"{key_prefix}_wf")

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
        workflow_filter=workflow_filter,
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


def render_records_table(df: pd.DataFrame, *, key: str, max_rows: int = 500) -> None:
    """Display records cleanly with consistent severity text and CSV export."""
    if df.empty:
        st.info("No records match the current selection.")
        return
    disp = _format_display_records(df.head(max_rows))
    if len(df) > max_rows:
        st.caption(f"Showing first {max_rows:,} of {len(df):,} matching records (export CSV for all rows).")
    st.dataframe(disp, hide_index=True, width="stretch")
    st.download_button(
        f"Download filtered records CSV ({len(df):,})",
        df.to_csv(index=False),
        file_name=f"vos_records_{key}.csv",
        mime="text/csv",
        key=f"dl_{key}",
    )


def render_metrics(df: pd.DataFrame, alerts_in_scope: pd.DataFrame) -> None:
    """Render top KPI strip."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Feedback", f"{len(df):,}")
    c2.metric("Actionable", f"{int(df['actionable'].sum()):,}" if not df.empty else "0")
    hc_cnt = int(df["severity"].isin(["high", "critical"]).sum()) if not df.empty else 0
    crit_cnt = int(df["severity"].eq("critical").sum()) if not df.empty else 0
    c3.metric(
        "High / Critical",
        f"{hc_cnt:,}",
        delta=f"{crit_cnt} critical" if crit_cnt else None,
        delta_color="off",
        delta_arrow="off",
    )
    c4.metric("Emerging alerts (week)", f"{len(alerts_in_scope)}")
    stores_cnt = int(df[df["is_operational"]]["store_id_resolved"].nunique()) if not df.empty else 0
    c5.metric("Affected stores", f"{stores_cnt}")


def render_evidence_drilldown(
    df: pd.DataFrame,
    tax: pd.DataFrame,
    *,
    key_prefix: str,
    allow_workflow: bool = True,
    allow_correction: bool = False,
) -> None:
    """Interactive original-evidence drilldown with optional workflow & human annotation forms."""
    if df.empty:
        return

    st.subheader("Original evidence drilldown & action triage")
    sample_df = df.sort_values(
        ["severity", "created_at"],
        ascending=[True, False],
        key=lambda s: s.map({"critical": 0, "high": 1, "medium": 2, "low": 3}) if s.name == "severity" else s,
    ).head(250)

    label_map = {
        r.feedback_id: (
            f"{r.feedback_id} · [{SEVERITY_LABELS.get(r.severity, r.severity)}] · "
            f"{r.issue_type_id} {r.issue_type[:28]} · "
            f"{r.store_name if pd.notna(r.store_name) else 'Unresolved store'} · "
            f"{str(r.text)[:45]}"
        )
        for r in sample_df.itertuples(index=False)
    }
    selected_id = st.selectbox(
        "Inspect original record",
        list(label_map.keys()),
        format_func=lambda fid: label_map[fid],
        key=f"{key_prefix}_select_fid",
    )
    row = df[df["feedback_id"].eq(selected_id)].iloc[0]

    # Card with raw evidence + immutable official prediction
    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        st.markdown(
            f"**Original Evidence (`{row['feedback_id']}`)** &nbsp; {severity_badge_html(row['severity'])}",
            unsafe_allow_html=True,
        )
        st.info(str(row["text"]))
        meta_cols = st.columns(3)
        meta_cols[0].caption(f"**Channel:** {CHANNEL_LABELS.get(row['channel'], row['channel'])}")
        meta_cols[1].caption(f"**Created:** {pd.Timestamp(row['created_at']):%d %b %Y %H:%M}")
        rating_txt = f"{int(row['rating'])}/5" if pd.notna(row["rating"]) else "N/A"
        meta_cols[2].caption(f"**Rating:** {rating_txt} · **Lang:** `{row['lang']}`")

        raw_store = row["store_id_original_raw"] if pd.notna(row["store_id_original_raw"]) else "Missing"
        res_store = (
            f"{row['store_name']} ({row['store_id_resolved']})"
            if pd.notna(row["store_id_resolved"])
            else "Unresolved"
        )
        st.caption(
            f"**Original `store_id`:** `{raw_store}` → **Resolved:** {res_store} "
            f"(`{row['store_method']}`, conf `{row['store_confidence']:.1f}`, "
            f"evidence_ok=`{bool(row['evidence_ok'])}`)"
        )
        st.caption(f"**Uncertainty reasons:** {row['uncertainty_reasons']}")

    with c_right:
        st.markdown("**Official Prediction (Immutable)**")
        st.write(f"**Issue:** `{row['issue_type_id']}` — {row['issue_type']}")
        if row["issue_description"]:
            st.caption(row["issue_description"])
        st.write(
            f"**Severity:** `{SEVERITY_LABELS.get(row['severity'], row['severity'])}` "
            f"(policy floor: `{row['policy_floor']}`) · **Actionable:** `{int(row['actionable'])}`"
        )
        st.write(f"**Owner:** {row['owner_function']} · **Margin:** `{row['issue_margin']:.3f}`")
        st.caption(f"**Escalation reason:** {row['escalation_reason']}")
        st.success(f"**Recommended action:** {row['recommended_action']}")

    # Show current local state overlay if present
    db_path = active_db_path()
    wf_existing = get_workflow_status(feedback_item_key(selected_id), db_path=db_path)
    has_hc = bool(row.get("has_human_correction", False))
    if wf_existing or has_hc:
        b1, b2 = st.columns(2)
        if wf_existing:
            b1.info(
                f"Workflow status: **{STATUS_LABELS.get(wf_existing['status'], wf_existing['status'])}** "
                f"· Owner: `{wf_existing['owner'] or 'Unassigned'}` · Updated: `{wf_existing['updated_at']}`"
            )
        if has_hc:
            b2.warning(
                f"Human annotation (separate from official predictions): "
                f"`{row['human_issue_type_id']}` · `{str(row['human_severity']).upper()}` · "
                f"actionable=`{int(row['human_actionable'])}` · Reason: {row['human_correction_reason'] or '—'}"
            )

    if allow_workflow or allow_correction:
        t_cols = st.columns(2 if (allow_workflow and allow_correction) else 1)
        col_idx = 0

        if allow_workflow:
            with t_cols[col_idx]:
                with st.form(f"{key_prefix}_wf_form_{selected_id}"):
                    st.markdown("**Update Workflow Status** *(persisted in local_state)*")
                    cur_status = wf_existing["status"] if wf_existing else "open"
                    status_idx = WORKFLOW_STATUSES.index(cur_status) if cur_status in WORKFLOW_STATUSES else 0
                    new_status = st.selectbox(
                        "Status",
                        WORKFLOW_STATUSES,
                        index=status_idx,
                        format_func=lambda s: STATUS_LABELS[s],
                    )
                    new_owner = st.text_input(
                        "Assigned owner",
                        value=wf_existing["owner"] if wf_existing else str(row["owner_function"]),
                    )
                    new_notes = st.text_area(
                        "Action / verification notes",
                        value=wf_existing["notes"] if wf_existing else "",
                        height=70,
                    )
                    actor = st.text_input("Updated by", value="Duty Manager")
                    if st.form_submit_button("Save workflow status"):
                        upsert_workflow_status(
                            feedback_item_key(selected_id),
                            new_status,
                            item_type="feedback",
                            owner=new_owner,
                            notes=new_notes,
                            updated_by=actor,
                            feedback_id=selected_id,
                            store_id=str(row["store_id_resolved"]) if pd.notna(row["store_id_resolved"]) else None,
                            issue_type_id=str(row["issue_type_id"]),
                            db_path=db_path,
                        )
                        st.success(f"Saved workflow status '{STATUS_LABELS[new_status]}' for {selected_id}.")
                        st.rerun()
            col_idx += 1

        if allow_correction:
            with t_cols[col_idx]:
                issue_ids = tax["issue_type_id"].tolist()
                issue_names = dict(zip(tax["issue_type_id"], tax["issue_type"]))
                default_issue = (
                    row["human_issue_type_id"] if has_hc and pd.notna(row["human_issue_type_id"]) else row["issue_type_id"]
                )
                default_sev = (
                    row["human_severity"] if has_hc and pd.notna(row["human_severity"]) else row["severity"]
                )
                default_act = (
                    int(row["human_actionable"]) if has_hc and pd.notna(row["human_actionable"]) else int(row["actionable"])
                )
                default_store = (
                    str(row["human_store_id"])
                    if has_hc and pd.notna(row.get("human_store_id"))
                    else (str(row["store_id_resolved"]) if pd.notna(row["store_id_resolved"]) else "")
                )

                with st.form(f"{key_prefix}_hc_form_{selected_id}"):
                    st.markdown("**Optional Human Correction** *(never alters official submission or training)*")
                    corr_issue = st.selectbox(
                        "Corrected issue type",
                        issue_ids,
                        index=issue_ids.index(default_issue) if default_issue in issue_ids else 0,
                        format_func=lambda code: f"{code} · {issue_names.get(code, code)}",
                    )
                    corr_sev = st.selectbox(
                        "Corrected severity",
                        SEVERITIES,
                        index=SEVERITIES.index(default_sev) if default_sev in SEVERITIES else 0,
                        format_func=lambda s: SEVERITY_LABELS[s],
                    )
                    corr_act = st.selectbox(
                        "Corrected actionable",
                        [1, 0],
                        index=0 if default_act == 1 else 1,
                        format_func=lambda v: "1 — Actionable" if v == 1 else "0 — Not actionable",
                    )
                    corr_store = st.text_input("Corrected store_id (optional)", value=default_store)
                    corr_reason = st.text_input(
                        "Correction reason",
                        value=str(row.get("human_correction_reason", "")),
                        placeholder="e.g. Tamil complaint mentions child fall — critical safety",
                    )
                    reviewer = st.text_input("Reviewer", value=str(row.get("human_reviewer", "")) or "QA Reviewer")
                    c_btn1, c_btn2 = st.columns(2)
                    save_hc = c_btn1.form_submit_button("Save human correction")
                    clear_hc = c_btn2.form_submit_button("Clear correction")
                    if save_hc:
                        upsert_human_correction(
                            selected_id,
                            official_issue_type_id=str(row["issue_type_id"]),
                            official_severity=str(row["severity"]),
                            official_actionable=int(row["actionable"]),
                            corrected_issue_type_id=corr_issue,
                            corrected_severity=corr_sev,
                            corrected_actionable=corr_act,
                            corrected_store_id=corr_store,
                            correction_reason=corr_reason,
                            reviewer=reviewer,
                            db_path=db_path,
                        )
                        st.success(f"Recorded separate human annotation for {selected_id}. Official prediction preserved.")
                        st.rerun()
                    if clear_hc:
                        delete_human_correction(selected_id, reviewer=reviewer, db_path=db_path)
                        st.info(f"Cleared human annotation for {selected_id}.")
                        st.rerun()


# ==============================================================================
# Page 1: Executive overview
# ==============================================================================
def page_executive(scoped: pd.DataFrame, cur: pd.DataFrame, ff: pd.DataFrame, alerts_causal: pd.DataFrame, week: pd.Timestamp, region: str, tax: pd.DataFrame) -> None:
    render_metrics(cur, ff)

    if not ff.empty:
        alert_txt = " | ".join(
            f"{r['store_name']} · {r['issue_type_id']} (first detected {pd.Timestamp(r['first_detected_week']):%d %b}, obs {r['observed']:.0f} vs exp {r['expected']:.2f})"
            for r in ff.to_dict("records")
        )
        st.warning(f"**Emerging alert(s) this week:** {alert_txt}")

    top_tbl = summary(scoped, week, flags=ff)

    # Row 1 charts: Weekly trend (with selected week marker) + Severity mix by region
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Weekly feedback, actionable & high/critical trend")
        weekly = (
            scoped.groupby("week_start", as_index=False)
            .agg(
                Feedback=("feedback_id", "size"),
                Actionable=("actionable", "sum"),
                High_Critical=("severity", lambda s: int(s.isin(["high", "critical"]).sum())),
            )
            .rename(columns={"High_Critical": "High / Critical"})
        )
        if not weekly.empty:
            melted = weekly.melt(id_vars="week_start", var_name="Metric", value_name="Count")
            line = (
                alt.Chart(melted)
                .mark_line(point=True)
                .encode(
                    x=alt.X("week_start:T", title="Week starting"),
                    y=alt.Y("Count:Q", title="Records"),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=["Feedback", "Actionable", "High / Critical"],
                            range=["#123b4a", "#087e80", "#b91c1c"],
                        ),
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
                _style_chart(line + rule, height=280),
                width="stretch",
                theme=None,
                alt="Line chart of weekly feedback, actionable complaints, and high or critical complaints.",
            )
        else:
            st.info("No weekly data available.")

    with c_right:
        st.subheader("Severity mix by region (selected week)")
        sev_reg = cur.dropna(subset=["region"]).groupby(["region", "severity"], as_index=False).size()
        if not sev_reg.empty:
            sev_reg["severity_text"] = sev_reg["severity"].map(SEVERITY_LABELS)
            chart = (
                alt.Chart(sev_reg)
                .mark_bar()
                .encode(
                    x=alt.X("region:N", title="Region", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("size:Q", title="Feedback count", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    order=alt.Order("severity_order:Q"),
                    tooltip=["region:N", alt.Tooltip("severity_text:N", title="Severity"), alt.Tooltip("size:Q", title="Records")],
                )
                .transform_calculate(
                    severity_order="datum.severity == 'critical' ? 0 : datum.severity == 'high' ? 1 : datum.severity == 'medium' ? 2 : 3"
                )
            )
            st.altair_chart(
                _style_chart(chart, height=280),
                width="stretch",
                theme=None,
                alt="Stacked bar chart of feedback counts by region and severity.",
            )
        else:
            st.info("No regional records in this selection.")

    # Row 2 charts: Regional complaint rate + Top operational priorities
    c2_left, c2_right = st.columns(2)
    with c2_left:
        st.subheader("Regional complaint rate (% of feedback)")
        reg_agg = aggregate(cur.dropna(subset=["region"]), ["region"])
        if not reg_agg.empty:
            reg_agg["is_selected"] = reg_agg["region"].eq(region) if region != "All regions" else True
            bar = (
                alt.Chart(reg_agg)
                .mark_bar()
                .encode(
                    y=alt.Y("region:N", sort="-x", title=""),
                    x=alt.X("complaint_rate_pct:Q", title="Operational complaint rate (%)"),
                    color=alt.condition(
                        alt.datum.is_selected,
                        alt.value("#087e80"),
                        alt.value("#94a3b8"),
                    ),
                    tooltip=[
                        "region:N",
                        alt.Tooltip("complaint_rate_pct:Q", title="Rate (%)", format=".1f"),
                        alt.Tooltip("operational_complaints:Q", title="Operational"),
                        alt.Tooltip("total_feedback:Q", title="Total feedback"),
                        alt.Tooltip("high_or_critical:Q", title="High/Critical"),
                    ],
                )
            )
            st.altair_chart(
                _style_chart(bar, height=260, legend_bottom=False),
                width="stretch",
                theme=None,
                alt="Horizontal bar chart of operational complaint rate percentage by region.",
            )
        else:
            st.info("No regional comparison available for this week.")

    with c2_right:
        st.subheader("Top operational priorities (selected week)")
        if not top_tbl.empty:
            top8 = top_tbl.head(8).copy()
            top8["severity_text"] = top8["severity"].map(SEVERITY_LABELS)
            p_chart = (
                alt.Chart(top8)
                .mark_bar()
                .encode(
                    y=alt.Y("issue_type:N", sort="-x", title=""),
                    x=alt.X("complaints:Q", title="Complaints this week"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Max severity"),
                    tooltip=[
                        "issue_type_id:N",
                        "issue_type:N",
                        "owner_function:N",
                        alt.Tooltip("severity_text:N", title="Max severity"),
                        "complaints:Q",
                        alt.Tooltip("rate_pct:Q", title="Rate (%)", format=".1f"),
                        alt.Tooltip("priority:Q", title="Priority", format=".1f"),
                    ],
                )
            )
            st.altair_chart(
                _style_chart(p_chart, height=290, label_limit=220),
                width="stretch",
                theme=None,
                alt="Horizontal bar chart of top operational issue types by complaint count and max severity.",
            )
        else:
            st.info("No operational issues in this selection.")

    st.subheader("What needs attention this week? (Priority action summary)")
    if not top_tbl.empty:
        disp_top = top_tbl.drop(columns=["quotes"]).copy()
        disp_top["severity"] = disp_top["severity"].map(SEVERITY_LABELS).fillna(disp_top["severity"])
        st.dataframe(disp_top, hide_index=True, width="stretch")

        # Connected drilldown by selected issue type
        sel_issue = st.selectbox(
            "Drill down into original evidence for an issue type",
            top_tbl["issue_type_id"].tolist(),
            format_func=lambda code: f"{code} · {top_tbl.set_index('issue_type_id').loc[code, 'issue_type']}",
            key="exec_drill_issue",
        )
        issue_cur = cur[cur["issue_type_id"].eq(sel_issue)]
        st.caption(f"Showing {len(issue_cur)} original record(s) for `{sel_issue}` in week of {pd.Timestamp(week):%d %b %Y}.")
        render_evidence_drilldown(issue_cur, tax, key_prefix="exec_ev", allow_workflow=True, allow_correction=False)
    else:
        st.info("No operational feedback in this selection.")

    st.caption(
        "Rates use feedback volume (% of scoped feedback). Missing previous-week exposure yields unavailable trend rather than zero. "
        "Individual critical complaints appear in the action centre independently of emerging statistical alerts."
    )


# ==============================================================================
# Page 2: Emerging intelligence
# ==============================================================================
def page_emerging(
    m: pd.DataFrame,
    scoped: pd.DataFrame,
    ff: pd.DataFrame,
    alerts_causal: pd.DataFrame,
    week: pd.Timestamp,
    tax: pd.DataFrame,
) -> None:
    st.info(
        "Frozen H_final detector: uses a 12-week causal baseline, at most 3 flags/week, repeat suppression, "
        "and requires >=2 same-week, same-store citable evidence records. Ranking score / confidence is not a calibrated probability."
    )

    # Alerts scoped by selected region (or all) up to selected week
    scoped_ids = set(scoped["store_id_resolved"].dropna().unique())
    causal_scoped = alerts_causal[alerts_causal["store_id"].isin(scoped_ids)] if not alerts_causal.empty else alerts_causal

    st.subheader(f"Selected week alerts ({pd.Timestamp(week):%d %b %Y})")
    if ff.empty:
        st.success("No statistical alerts triggered in this reporting week under the current region filter.")
    else:
        for idx, r in enumerate(ff.to_dict("records")):
            with st.expander(
                f"{r['store_name']} · {r['issue_type_id']} ({r.get('issue_type', '')}) · "
                f"First detected: {pd.Timestamp(r['first_detected_week']):%d %b %Y} · Signals: {r['signals']}",
                expanded=(idx == 0),
            ):
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Observed (week)", f"{r['observed']:.0f}")
                k2.metric("Expected baseline", f"{r['expected']:.2f}")
                k3.metric("Ranking score", f"{r['ranking_score']:.2f}")
                k4.metric("First detected week", pd.Timestamp(r["first_detected_week"]).strftime("%d %b %Y"))
                st.write(
                    f"**Detection stage:** {r['detection_stage']} · **Owner:** {r.get('owner_function', 'Store Ops')} · "
                    f"**Policy floor:** `{str(r.get('policy_severity_floor', 'low')).upper()}`"
                    + (f" ({r['policy_reason']})" if pd.notna(r.get("policy_reason")) and str(r["policy_reason"]).strip() else "")
                )
                st.success(f"**Recommended department action:** {r['recommended_action']}")

    # Causal Alert History up to selected reporting week (NEVER leaks future weeks)
    st.subheader(f"Causal alert history (on or before {pd.Timestamp(week):%d %b %Y})")
    if causal_scoped.empty:
        st.info("No emerging alerts have occurred on or before this reporting week in the selected scope.")
        return

    db_path = active_db_path()
    wf_alerts = get_workflow_statuses(item_type="alert", db_path=db_path)
    wf_map = dict(zip(wf_alerts["item_key"], wf_alerts["status"])) if not wf_alerts.empty else {}

    hist_table = causal_scoped.copy()
    hist_table["alert_key"] = [
        alert_item_key(r["as_of_week_start"], r["store_id"], r["issue_type_id"])
        for r in hist_table.to_dict("records")
    ]
    hist_table["workflow_status"] = hist_table["alert_key"].map(lambda k: STATUS_LABELS.get(wf_map.get(k, "unassigned"), "Unassigned"))
    show_cols = [
        "as_of_week_start",
        "first_detected_week",
        "detection_stage",
        "store_name",
        "region",
        "issue_type_id",
        "issue_type",
        "owner_function",
        "observed",
        "expected",
        "ranking_score",
        "signals",
        "workflow_status",
    ]
    st.dataframe(hist_table[[c for c in show_cols if c in hist_table.columns]], hide_index=True, width="stretch")

    # Causal Alert Inspector: strictly cuts off feedback at selected alert's as_of_week_start
    st.subheader("Causal alert inspector & cited evidence")
    alert_records = hist_table.to_dict("records")
    default_idx = 0
    if not ff.empty:
        first_cur_key = alert_item_key(ff.iloc[0]["as_of_week_start"], ff.iloc[0]["store_id"], ff.iloc[0]["issue_type_id"])
        for i, rec in enumerate(alert_records):
            if rec["alert_key"] == first_cur_key:
                default_idx = i
                break

    selected_idx = st.selectbox(
        "Select historical alert to inspect causally",
        list(range(len(alert_records))),
        index=default_idx,
        format_func=lambda i: (
            f"{alert_records[i]['as_of_week_start']} · {alert_records[i]['store_name']} · "
            f"{alert_records[i]['issue_type_id']} ({alert_records[i]['detection_stage']})"
        ),
        key="em_select_alert",
    )
    sel_alert = alert_records[selected_idx]
    as_of_dt = pd.Timestamp(sel_alert["as_of_week_start"])
    causal_sunday = as_of_dt + pd.Timedelta(days=6)

    st.caption(
        f"**Causal boundary:** Showing feedback for **{sel_alert['store_name']}** strictly on or before "
        f"**{causal_sunday:%d %b %Y}** (week of {as_of_dt:%d %b %Y}). Future weeks are excluded. "
        f"First detected week: **{pd.Timestamp(sel_alert['first_detected_week']):%d %b %Y}**."
    )

    series = causal_alert_history(m, sel_alert["store_id"], sel_alert["issue_type_id"], sel_alert["as_of_week_start"])
    if not series.empty:
        bar = (
            alt.Chart(series)
            .mark_bar(color="#087e80", opacity=0.85)
            .encode(
                x=alt.X("week_start:T", title="Week starting (causal <= as-of week)"),
                y=alt.Y("complaints:Q", title=f"{sel_alert['issue_type_id']} complaints"),
                tooltip=[
                    alt.Tooltip("week_start:T", title="Week"),
                    alt.Tooltip("complaints:Q", title="Issue complaints"),
                    alt.Tooltip("store_feedback:Q", title="Store total feedback"),
                    alt.Tooltip("rate_pct:Q", title="Issue rate (%)", format=".1f"),
                ],
            )
        )
        exp_line = (
            alt.Chart(pd.DataFrame({"expected": [float(sel_alert["expected"])]}))
            .mark_rule(color="#b91c1c", strokeDash=[4, 4], strokeWidth=2)
            .encode(y="expected:Q")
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

    # Cited evidence records
    ev_ids = [x for x in str(sel_alert["evidence_feedback_ids"]).split(";") if x]
    ev_df = m[m["feedback_id"].isin(ev_ids) & (m["week_start"] <= as_of_dt)].copy()
    st.markdown(f"**Cited evidence records ({len(ev_df)} of {len(ev_ids)}):**")
    render_records_table(ev_df, key=f"em_ev_{sel_alert['store_id']}_{sel_alert['as_of_week_start']}")
    render_evidence_drilldown(
        ev_df,
        tax,
        key_prefix=f"em_drill_{sel_alert['store_id']}_{sel_alert['as_of_week_start']}",
        allow_workflow=True,
        allow_correction=False,
    )

    # Alert Workflow Triage Form
    ak = sel_alert["alert_key"]
    cur_wf = get_workflow_status(ak, db_path=db_path)
    with st.form(f"alert_wf_{ak}"):
        st.markdown("**Alert Workflow Status** *(persisted separately in local_state)*")
        c1, c2, c3 = st.columns([1, 1, 1.5])
        st_idx = WORKFLOW_STATUSES.index(cur_wf["status"]) if cur_wf and cur_wf["status"] in WORKFLOW_STATUSES else 0
        a_status = c1.selectbox("Status", WORKFLOW_STATUSES, index=st_idx, format_func=lambda s: STATUS_LABELS[s])
        a_owner = c2.text_input("Owner", value=cur_wf["owner"] if cur_wf else str(sel_alert.get("owner_function", "Store Ops")))
        a_actor = c3.text_input("Updated by", value="Regional Lead")
        a_notes = st.text_input("Investigation notes", value=cur_wf["notes"] if cur_wf else "")
        if st.form_submit_button("Save alert status"):
            upsert_workflow_status(
                ak,
                a_status,
                item_type="alert",
                owner=a_owner,
                notes=a_notes,
                updated_by=a_actor,
                as_of_week_start=sel_alert["as_of_week_start"],
                store_id=sel_alert["store_id"],
                issue_type_id=sel_alert["issue_type_id"],
                db_path=db_path,
            )
            st.success(f"Saved alert workflow status '{STATUS_LABELS[a_status]}'.")
            st.rerun()


# ==============================================================================
# Page 3: Regional intelligence
# ==============================================================================
def page_regional(m: pd.DataFrame, scoped: pd.DataFrame, cur: pd.DataFrame, ff: pd.DataFrame, week: pd.Timestamp, region: str, tax: pd.DataFrame) -> None:
    week_str = pd.Timestamp(week).strftime("%Y-%m-%d")
    active_art = active_artifacts_dir()
    ds_key = str(st.session_state.get("vos_dataset_key", "original"))

    # Printable report HTML & PDF downloads
    st.subheader("Weekly one-page regional brief (HTML & PDF)")
    brief_region: str | None = region
    if region == "All regions":
        reg_choices = sorted(m["region"].dropna().unique().tolist())
        if reg_choices:
            if st.session_state.get("reg_brief_picker") not in reg_choices:
                st.session_state["reg_brief_picker"] = reg_choices[0]
            brief_region = st.selectbox(
                "Select a region to download or preview its printable brief (sidebar is currently 'All regions')",
                reg_choices,
                key="reg_brief_picker",
            )
        else:
            brief_region = None

    if brief_region is None:
        st.info("No resolved regions available for printable briefs in this dataset.")
    else:
        html_path = active_art / "reports" / f"{week_str}_{brief_region}.html"
        pdf_path = active_art / "reports" / f"{week_str}_{brief_region}.pdf"
        dl_c1, dl_c2 = st.columns(2)
        if html_path.exists():
            dl_c1.download_button(
                f"Download HTML brief ({brief_region})",
                html_path.read_bytes(),
                file_name=html_path.name,
                mime="text/html",
                key=f"dl_html_{ds_key}_{week_str}_{brief_region}",
            )
        else:
            dl_c1.warning(f"HTML brief artifact not found: {html_path.name}")

        if pdf_path.exists():
            dl_c2.download_button(
                f"Download PDF brief ({brief_region})",
                pdf_path.read_bytes(),
                file_name=pdf_path.name,
                mime="application/pdf",
                key=f"dl_pdf_{ds_key}_{week_str}_{brief_region}",
            )
        else:
            dl_c2.caption("PDF brief artifact not generated yet; open the downloaded HTML brief and use Print → Save as PDF.")

        if html_path.exists():
            with st.expander(f"Preview printable HTML brief · {brief_region} ({week_str})"):
                st.iframe(html_path.read_text(encoding="utf-8"), height=460)

    render_metrics(cur, ff)

    # Connected Regional Charts
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Regional weekly feedback vs actionable trend")
        reg_weekly = (
            scoped.groupby("week_start", as_index=False)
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
                        scale=alt.Scale(domain=["Feedback", "Actionable"], range=["#123b4a", "#087e80"]),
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
        st.subheader("Department actionable workload by severity")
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

    st.subheader("Top operational concerns")
    top_tbl = summary(scoped, week, flags=ff)
    if not top_tbl.empty:
        disp = top_tbl.drop(columns=["quotes"]).copy()
        disp["severity"] = disp["severity"].map(SEVERITY_LABELS).fillna(disp["severity"])
        st.dataframe(disp, hide_index=True, width="stretch")
    else:
        st.info("No operational issues in this selection.")

    st.subheader("Immediate critical escalations")
    crit = cur[cur["severity"].eq("critical")]
    render_records_table(crit, key=f"reg_crit_{region}_{week_str}")
    if not crit.empty:
        render_evidence_drilldown(crit, tax, key_prefix="reg_crit", allow_workflow=True, allow_correction=False)


# ==============================================================================
# Page 4: Store intelligence
# ==============================================================================
def page_store(
    m: pd.DataFrame,
    scoped: pd.DataFrame,
    alerts_causal: pd.DataFrame,
    week: pd.Timestamp,
    tax: pd.DataFrame,
) -> None:
    stores = (
        scoped[["store_id_resolved", "store_name"]]
        .dropna()
        .drop_duplicates()
        .sort_values("store_name")
    )
    if stores.empty:
        st.info("No resolved stores available in this scope.")
        return

    alert_stores = set(alerts_causal["store_id"].unique()) if not alerts_causal.empty else set()
    name_map = dict(zip(stores["store_id_resolved"], stores["store_name"]))
    sid = st.selectbox(
        "Store",
        stores["store_id_resolved"].tolist(),
        format_func=lambda x: f"{name_map[x]} {'[ALERT HISTORY]' if x in alert_stores else ''}",
        key="store_select",
    )

    sm = scoped[scoped["store_id_resolved"].eq(sid)]
    if sm.empty:
        st.info("Selected store has no records in this scope.")
        return
    s = sm.iloc[0]
    sm_week = sm[sm["week_start"].eq(week)]
    store_alerts = alerts_causal[alerts_causal["store_id"].eq(sid)] if not alerts_causal.empty else pd.DataFrame()

    sqft_txt = f"{s['size_sqft']:,.0f} sq ft" if pd.notna(s.get("size_sqft")) else "N/A sq ft"
    footfall_txt = f"{s['avg_weekly_footfall']:,.0f}" if pd.notna(s.get("avg_weekly_footfall")) else "N/A"
    st.markdown(
        f"### {s['store_name']} (`{sid}`)\n"
        f"{s['city']} · {s['region']} · {s['format']} · {sqft_txt} · "
        f"Estimated weekly footfall: {footfall_txt}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Feedback (selected week)", f"{len(sm_week):,}")
    k2.metric("High / Critical (week)", f"{int(sm_week['severity'].isin(['high', 'critical']).sum())}")
    op_rate = (100.0 * sm_week["is_operational"].mean()) if len(sm_week) else 0.0
    k3.metric("Operational rate (week)", f"{op_rate:.1f}%")
    if not store_alerts.empty:
        first_w = pd.Timestamp(store_alerts["first_detected_week"].min()).strftime("%d %b %Y")
        k4.metric(
            "First detected alert",
            first_w,
            delta=f"{len(store_alerts)} causal alert(s)",
            delta_color="off",
            delta_arrow="off",
        )
        with st.expander(f"Causal emerging alerts for {s['store_name']} (on or before {pd.Timestamp(week):%d %b %Y})"):
            st.dataframe(
                store_alerts[
                    [c for c in ["as_of_week_start", "first_detected_week", "detection_stage", "issue_type_id", "issue_type", "observed", "expected", "signals"] if c in store_alerts.columns]
                ],
                hide_index=True,
                width="stretch",
            )
    else:
        k4.metric("Causal emerging alerts", "0")

    # Connected charts: Store rate vs Regional average + Store issues by severity
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Store operational rate (%) vs region average")
        st_wk = (
            sm.groupby("week_start", as_index=False)
            .agg(rate_pct=("is_operational", lambda x: 100.0 * x.mean()))
            .assign(Series=s["store_name"])
        )
        reg_df = m[m["region"].eq(s["region"])] if pd.notna(s["region"]) else m
        reg_wk = (
            reg_df.groupby("week_start", as_index=False)
            .agg(rate_pct=("is_operational", lambda x: 100.0 * x.mean()))
            .assign(Series=f"{s['region']} average")
        )
        combined = pd.concat([st_wk, reg_wk], ignore_index=True)
        if not combined.empty:
            line = (
                alt.Chart(combined)
                .mark_line(point=True)
                .encode(
                    x=alt.X("week_start:T", title="Week starting"),
                    y=alt.Y("rate_pct:Q", title="Operational complaint rate (%)"),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(domain=[s["store_name"], f"{s['region']} average"], range=["#087e80", "#94a3b8"]),
                    ),
                    tooltip=[alt.Tooltip("week_start:T", title="Week"), "Series:N", alt.Tooltip("rate_pct:Q", format=".1f")],
                )
            )
            rule = (
                alt.Chart(pd.DataFrame({"week_start": [pd.Timestamp(week)]}))
                .mark_rule(color="#d97706", strokeDash=[4, 4], strokeWidth=2)
                .encode(x="week_start:T")
            )
            st.altair_chart(
                _style_chart(line + rule, height=280),
                width="stretch",
                theme=None,
                alt="Line chart comparing store operational complaint rate against regional average.",
            )

    with c_right:
        st.subheader("Store issue breakdown by severity (26w)")
        op_sm = sm[sm["is_operational"]]
        iss_sev = op_sm.groupby(["issue_type", "severity"], as_index=False).size()
        if not iss_sev.empty:
            top_issues = (
                op_sm.groupby("issue_type").size().sort_values(ascending=False).head(8).index.tolist()
            )
            iss_sev = iss_sev[iss_sev["issue_type"].isin(top_issues)].copy()
            iss_sev["severity_text"] = iss_sev["severity"].map(SEVERITY_LABELS)
            bar = (
                alt.Chart(iss_sev)
                .mark_bar()
                .encode(
                    y=alt.Y("issue_type:N", sort=top_issues, title=""),
                    x=alt.X("size:Q", title="Complaints", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    tooltip=["issue_type:N", alt.Tooltip("severity_text:N", title="Severity"), "size:Q"],
                )
            )
            st.altair_chart(
                _style_chart(bar, height=280, label_limit=220),
                width="stretch",
                theme=None,
                alt="Stacked horizontal bar chart of store issues by severity.",
            )
        else:
            st.info("No operational issues recorded for this store.")

    st.subheader("Store weekly top issues")
    store_flags = (
        alerts_causal[alerts_causal["store_id"].isin(sm["store_id_resolved"])]
        if not alerts_causal.empty
        else alerts_causal
    )
    top_tbl = summary(sm, week, flags=store_flags)
    if not top_tbl.empty:
        disp = top_tbl.drop(columns=["quotes"]).copy()
        disp["severity"] = disp["severity"].map(SEVERITY_LABELS).fillna(disp["severity"])
        st.dataframe(disp, hide_index=True, width="stretch")
    else:
        st.info("No operational feedback for this store in the selected week.")

    st.subheader("Selected week store feedback")
    render_records_table(sm_week, key=f"store_{sid}_{pd.Timestamp(week):%Y%m%d}")
    render_evidence_drilldown(sm_week, tax, key_prefix="store_ev", allow_workflow=True, allow_correction=False)


# ==============================================================================
# Page 5: Department action centre
# ==============================================================================
def page_action_centre(scoped: pd.DataFrame, cur: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    st.warning(
        "High and critical complaints require owner review immediately. Recommendations come from taxonomy-mapped action "
        "templates; triage status is tracked locally without modifying official predictions."
    )

    action_full = scoped[scoped["actionable"].eq(1) | scoped["severity"].isin(["high", "critical"])]
    action_cur = cur[cur["actionable"].eq(1) | cur["severity"].isin(["high", "critical"])]

    df = _render_filter_panel(
        action_cur,
        key_prefix="act",
        week=week,
        default_review="All",
        show_department=True,
        allow_multi_week_scope=True,
        full_df=action_full,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Action queue", f"{len(df):,}")
    k2.metric("Critical", f"{int(df['severity'].eq('critical').sum()) if not df.empty else 0:,}")
    k3.metric("High", f"{int(df['severity'].eq('high').sum()) if not df.empty else 0:,}")
    resolved_cnt = int(df["workflow_status"].isin(["resolved", "dismissed"]).sum()) if not df.empty else 0
    k4.metric("Triaged (Resolved/Dismissed)", f"{resolved_cnt:,}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Department backlog by severity")
        if not df.empty:
            dep_sev = df.groupby(["owner_function", "severity"], as_index=False).size()
            dep_sev["severity_text"] = dep_sev["severity"].map(SEVERITY_LABELS)
            chart = (
                alt.Chart(dep_sev)
                .mark_bar()
                .encode(
                    y=alt.Y("owner_function:N", sort="-x", title=""),
                    x=alt.X("size:Q", title="Complaints", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    tooltip=["owner_function:N", alt.Tooltip("severity_text:N", title="Severity"), "size:Q"],
                )
                .properties(height=240)
            )
            st.altair_chart(
                _style_chart(chart, height=250, label_limit=180),
                width="stretch",
                theme=None,
                alt="Stacked horizontal bar chart of department backlog by severity.",
            )
        else:
            st.info("No matching department items.")

    with c_right:
        st.subheader("Workflow triage status")
        if not df.empty:
            wf_cnt = df.groupby("workflow_status", as_index=False).size()
            wf_cnt["status_label"] = wf_cnt["workflow_status"].map(lambda s: STATUS_LABELS.get(s, s))
            bar = (
                alt.Chart(wf_cnt)
                .mark_bar(color="#087e80")
                .encode(
                    y=alt.Y("status_label:N", sort="-x", title=""),
                    x=alt.X("size:Q", title="Records"),
                    tooltip=["status_label:N", "size:Q"],
                )
            )
            st.altair_chart(
                _style_chart(bar, height=250, legend_bottom=False, label_limit=180),
                width="stretch",
                theme=None,
                alt="Horizontal bar chart of workflow triage statuses.",
            )
        else:
            st.info("No matching workflow items.")

    render_records_table(df, key="action_centre")
    render_evidence_drilldown(df, tax, key_prefix="act_ev", allow_workflow=True, allow_correction=False)


# ==============================================================================
# Page 6: Needs Review
# ==============================================================================
def page_needs_review(scoped: pd.DataFrame, cur: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    st.info(
        "Review triggers: low SVM issue margin (<0.539), uncertain/unresolved store assignment, or serious multilingual "
        "complaint (non-English high/critical). Language tags are heuristic estimates. Optional human corrections are "
        "stored separately in FULL_CODE/local_state and NEVER modify official predictions or classifier training."
    )

    df = _render_filter_panel(
        cur,
        key_prefix="rev",
        week=week,
        default_review="Any review trigger",
        show_department=False,
        allow_multi_week_scope=True,
        full_df=scoped,
    )

    # Serious multilingual visibility banner & KPIs
    low_m = int(df["needs_review"].eq(1).sum()) if not df.empty else 0
    unc_s = int(df["is_uncertain_store"].sum()) if not df.empty else 0
    multi_hc = int(df["is_serious_multilingual"].sum()) if not df.empty else 0
    corr_cnt = int(df["has_human_correction"].sum()) if not df.empty and "has_human_correction" in df else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Records in review slice", f"{len(df):,}")
    k2.metric("Low margin (<0.539)", f"{low_m:,}")
    k3.metric("Uncertain store", f"{unc_s:,}")
    k4.metric("Serious multilingual (non-en H/C)", f"{multi_hc:,}")
    k5.metric("Human annotations logged", f"{corr_cnt:,}")

    if multi_hc > 0:
        multi_langs = df[df["is_serious_multilingual"]]["lang"].value_counts().to_dict()
        breakdown = ", ".join(f"{k}: {v}" for k, v in multi_langs.items())
        st.warning(
            f"**Serious multilingual visibility:** {multi_hc} high/critical non-English complaint(s) in current view "
            f"({breakdown}). Note known model limitation on Tamil/Marathi critical child-injury complaints — verify original text."
        )

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Uncertainty reasons breakdown")
        if not df.empty:
            reason_rows = pd.DataFrame(
                [
                    {"Reason": "Low issue margin", "Count": low_m},
                    {"Reason": "Unresolved store", "Count": int(df["store_method"].eq("unresolved").sum())},
                    {"Reason": "Fuzzy / ambiguous store", "Count": int(df["store_method"].isin(["text_fuzzy", "ambiguous"]).sum())},
                    {"Reason": "Serious multilingual (non-en H/C)", "Count": multi_hc},
                ]
            )
            r_chart = (
                alt.Chart(reason_rows)
                .mark_bar(color="#087e80")
                .encode(
                    y=alt.Y("Reason:N", sort="-x", title=""),
                    x=alt.X("Count:Q", title="Records"),
                    tooltip=["Reason:N", "Count:Q"],
                )
                .properties(height=230)
            )
            st.altair_chart(
                _style_chart(r_chart, height=240, legend_bottom=False, label_limit=230),
                width="stretch",
                theme=None,
                alt="Horizontal bar chart breaking down review uncertainty reasons.",
            )

    with c_right:
        st.subheader("Language × Severity distribution")
        if not df.empty:
            ls = df.groupby(["lang", "severity"], as_index=False).size()
            ls["severity_text"] = ls["severity"].map(SEVERITY_LABELS)
            l_chart = (
                alt.Chart(ls)
                .mark_bar()
                .encode(
                    x=alt.X("lang:N", title="Estimated language", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("size:Q", title="Records", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    tooltip=["lang:N", alt.Tooltip("severity_text:N", title="Severity"), "size:Q"],
                )
            )
            st.altair_chart(
                _style_chart(l_chart, height=250),
                width="stretch",
                theme=None,
                alt="Stacked bar chart of review-flagged records by estimated language and severity.",
            )

    render_records_table(df, key="needs_review")
    render_evidence_drilldown(df, tax, key_prefix="rev_ev", allow_workflow=True, allow_correction=True)


# ==============================================================================
# Page 7: Feedback explorer
# ==============================================================================
def page_explorer(scoped: pd.DataFrame, cur: pd.DataFrame, week: pd.Timestamp, tax: pd.DataFrame) -> None:
    df = _render_filter_panel(
        cur,
        key_prefix="exp",
        week=week,
        default_review="All",
        show_department=True,
        allow_multi_week_scope=True,
        full_df=scoped,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching records", f"{len(df):,}")
    k2.metric("Actionable", f"{int(df['actionable'].sum()) if not df.empty else 0:,}")
    k3.metric("High / Critical", f"{int(df['severity'].isin(['high', 'critical']).sum()) if not df.empty else 0:,}")
    k4.metric("Non-English", f"{int(df['lang'].ne('en').sum()) if not df.empty else 0:,}")

    if not df.empty:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Channel × Severity mix")
            cs = df.groupby(["channel", "severity"], as_index=False).size()
            cs["severity_text"] = cs["severity"].map(SEVERITY_LABELS)
            cs["channel_label"] = cs["channel"].map(lambda c: CHANNEL_LABELS.get(c, c))
            chart = (
                alt.Chart(cs)
                .mark_bar()
                .encode(
                    y=alt.Y("channel_label:N", sort="-x", title=""),
                    x=alt.X("size:Q", title="Records", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    tooltip=[alt.Tooltip("channel_label:N", title="Channel"), alt.Tooltip("severity_text:N", title="Severity"), "size:Q"],
                )
            )
            st.altair_chart(
                _style_chart(chart, height=240, label_limit=180),
                width="stretch",
                theme=None,
                alt="Stacked horizontal bar chart of feedback channel by severity.",
            )

        with c_right:
            st.subheader("Language breakdown")
            lg = df.groupby(["lang", "severity"], as_index=False).size()
            lg["severity_text"] = lg["severity"].map(SEVERITY_LABELS)
            l_chart = (
                alt.Chart(lg)
                .mark_bar()
                .encode(
                    x=alt.X("lang:N", title="Estimated language", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("size:Q", title="Records", stack="zero"),
                    color=alt.Color("severity:N", scale=severity_scale(), sort=SEVERITY_ORDER, title="Severity"),
                    tooltip=["lang:N", alt.Tooltip("severity_text:N", title="Severity"), "size:Q"],
                )
            )
            st.altair_chart(
                _style_chart(l_chart, height=240),
                width="stretch",
                theme=None,
                alt="Stacked bar chart of feedback records by estimated language and severity.",
            )

    render_records_table(df, key="explorer")
    render_evidence_drilldown(df, tax, key_prefix="exp_ev", allow_workflow=True, allow_correction=False)


# ==============================================================================
# Page 8: Evaluation & transparency
# ==============================================================================
def page_evaluation(total_rows: int | None = None) -> None:
    active_art = active_artifacts_dir()
    db_path = active_db_path()
    st.markdown(
        """
**Production model:** TF-IDF word (1–2 gram) + character (2–5 gram) + metadata features with linear SVMs and deterministic policy rules. Runs 100% offline on CPU.

**Why TF-IDF + linear SVM:** Embedding hybrids added negligible measured benefit (+0.004 on official folds, tied on independent evaluation) while substantially increasing CPU time.

**Reported classifier findings (distinct evaluation settings):**
- **Official CV validation:** **94.3%** weighted classification score (`0.5 * Macro-F1(issue) + 0.25 * Weighted-F1(severity) + 0.25 * F1(actionable)`).
- **Mean time-split validation:** **92.3%** weighted classification score.
- **Independent AI-labelled estimate:** **90.9%** weighted classification score.
- **In-sample training diagnostic (`score.json`):** **1.000** on the 3,000 public training records — diagnostic only, NOT a generalisation or hidden-test estimate.

**Reported emerging-detector (`H_final`) findings:**
- **91%** detection coverage on held-out simulated incidents with **2.0** false alerts/week on incident-free simulations.
- Public worked example (`IT17` at `ST-D69EG`): **+1 week** lead time (`lead_score = 0.500`), **100%** evidence-valid flags (`5/5` in scored half, `12/12` overall).

**Known limitations & risks:**
- **Multilingual critical recall:** Tamil/Marathi critical complaints, especially child-injury narratives, remain weaker (1/5 critical recall on a small independent AI-labelled sample).
- **Large-store detection:** High-volume Hyper stores require larger proportional spikes to clear normalised thresholds.
- **Heuristic metadata:** Language tags (`en`/`hi`/`ta`/`mr`) are heuristic estimates; fuzzy store matches (`text_fuzzy`) are exploratory and cannot support official emerging flag evidence.
- **Unverified stream:** Single unverified posts are not proof of systemic incidents, though individual critical safety/hygiene/misconduct complaints always escalate immediately.

**Priority & separation of concerns:**
- Management priority (`100 * max_severity + 10 * ((mean_severity_rank - 1) / 3) + 15 * actionable_frac + min(15, 5 * ln(1 + complaints)) + min(15, rate_pct) + min(10, max(0, trend_pp)) + min(10, 2 * affected_stores) + (10 if emerging_alerts > 0 else 0) + min(10, 2.5 * evidence_count)` — bounded at `<95` extra points above `100 * max_severity` so severity bands strictly dominate) guides dashboard triage only and never alters `H_final` ranking or competition submissions.
- **Human corrections & workflow governance:** Optional human corrections and triage workflow statuses are persisted separately in SQLite (`FULL_CODE/local_state/workflow.db` or dataset-scoped `workflow.db`). They **never** overwrite `submission/R5_predictions.csv`, `FULL_CODE/artifacts/feedback_enriched.csv`, or classifier training inputs.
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

    st.subheader("Local workflow & human-correction state")
    ws = workflow_summary(db_path=db_path)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Workflow items tracked", ws["total_workflow_items"])
    c2.metric("Feedback triaged", ws["feedback_workflow_items"])
    c3.metric("Alerts triaged", ws["alert_workflow_items"])
    c4.metric("Separate human annotations", ws["human_corrections"])

    hc_df = get_human_corrections(db_path=db_path)
    if not hc_df.empty:
        with st.expander(f"Recorded human corrections ({len(hc_df)}) — separate from official predictions"):
            st.dataframe(hc_df, hide_index=True, width="stretch")

    audit_df = get_audit_log(limit=50, db_path=db_path)
    if not audit_df.empty:
        with st.expander(f"Recent local workflow audit log ({len(audit_df)} events)"):
            st.dataframe(audit_df, hide_index=True, width="stretch")

    st.subheader("Build, verification & evaluator artifacts")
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
    with st.expander("Dataset Manager — Select, Preview & Process Dataset", expanded=False):
        active_art = active_artifacts_dir()
        active_name = str(st.session_state.get("vos_dataset_name", "Original competition dataset"))
        active_key = str(st.session_state.get("vos_dataset_key", "original"))
        active_src = str(st.session_state.get("vos_source_dir", resolve_original_data_dir()))
        active_hash = str(st.session_state.get("vos_dataset_hash", ""))
        build_secs = st.session_state.get("vos_build_seconds")
        build_txt = f"{float(build_secs):.2f}s" if build_secs is not None else "Pre-built artifacts"
        hash_txt = f"`{active_hash}`" if active_hash else "built-in"

        st.info(
            f"**Active dataset:** {active_name} (`{active_key}`, hash {hash_txt}) · "
            f"**Build time:** {build_txt}\n\n"
            f"**Artifacts:** `{active_art}` · **Source:** `{active_src}`\n\n"
            f"Official submission files & original dataset remain protected."
        )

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
                st.session_state["vos_dataset_key"] = result["dataset_key"]
                st.session_state["vos_dataset_name"] = result["dataset_name"]
                st.session_state["vos_artifacts_dir"] = result["artifacts_dir"]
                st.session_state["vos_source_dir"] = result["source_dir"]
                st.session_state["vos_build_seconds"] = result["build_seconds"]
                st.session_state["vos_dataset_hash"] = result["dataset_hash"]
                _clear_dataset_widget_state(reset_manager_inputs=False)
                st.rerun()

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
                m5.metric("Preview dates", f"{d_min} → {d_max}")

            files_info = validation.get("files") or []
            if files_info:
                st.markdown("**Required files status**")
                st.dataframe(pd.DataFrame(files_info), hide_index=True, width="stretch")

            preview_df = validation.get("preview")
            if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
                st.markdown("**Feedback preview (first 5 rows)**")
                st.dataframe(preview_df, hide_index=True, width="stretch")


# ==============================================================================
# App entrypoint
# ==============================================================================
def main() -> None:
    st.set_page_config(page_title="Voice of Store · Saffron Retail Group", page_icon="◈", layout="wide")
    _init_dataset_state()
    st.markdown(
        """
        <style>
        :root, .stApp {
            color-scheme: light;
            --vos-bg: #f4f7fa;
            --vos-surface: #ffffff;
            --vos-ink: #123b4a;
            --vos-muted: #3b5563;
            --vos-primary: #087e80;
            --vos-primary-dark: #065f61;
            --vos-border: #cbd5e1;
        }
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: var(--vos-bg);
            color: var(--vos-ink);
            max-width: 100%;
            overflow-x: clip;
        }
        [data-testid="stHeader"] {
            background: rgba(244, 247, 250, 0.94);
            color: var(--vos-ink);
            backdrop-filter: blur(6px);
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 100%;
            overflow-x: clip;
        }

        /* Explicit high-contrast text & light surfaces (resilient even without launcher CLI theme flags) */
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] strong,
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label p,
        [data-testid="stCheckbox"] label p,
        [data-baseweb="tab"] {
            color: var(--vos-ink);
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: var(--vos-muted) !important;
            opacity: 1 !important;
        }
        [data-testid="stAppViewContainer"] code {
            color: #0f3340;
            background-color: #e6eff4;
        }

        /* Headings with responsive scaling & clean wrapping */
        h1, h2, h3, h4 {
            color: var(--vos-ink);
            letter-spacing: -0.01em;
            overflow-wrap: break-word;
            word-break: normal;
        }
        [data-testid="stMain"] h1 {
            font-size: clamp(1.5rem, 2.8vw, 2.25rem) !important;
            line-height: 1.2 !important;
            margin-bottom: 0.25rem !important;
        }
        [data-testid="stMain"] h2 {
            font-size: clamp(1.2rem, 2.1vw, 1.55rem) !important;
            line-height: 1.25 !important;
        }
        [data-testid="stMain"] h3 {
            font-size: clamp(1.05rem, 1.55vw, 1.28rem) !important;
            line-height: 1.3 !important;
            margin-top: 0.5rem !important;
            margin-bottom: 0.5rem !important;
        }

        /* Sidebar styling & comfortable touch targets */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div {
            background-color: var(--vos-surface);
            color: var(--vos-ink);
            border-right: 1px solid var(--vos-border);
        }
        [data-testid="stSidebar"] h1 {
            font-size: 1.35rem !important;
            line-height: 1.25 !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 2px;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            min-height: 36px;
            padding: 5px 8px;
            border-radius: 8px;
            transition: background-color 0.15s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background-color: #eef6f7;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background-color: #e2f2f2;
            font-weight: 600;
        }
        [data-testid="stExpandSidebarButton"] button,
        [data-testid="stSidebarCollapseButton"] button {
            color: var(--vos-ink) !important;
            background-color: var(--vos-surface) !important;
            border: 1px solid var(--vos-border) !important;
            border-radius: 8px !important;
            min-width: 36px;
            min-height: 36px;
        }

        /* Form inputs, selectboxes, expanders, alerts, tabs, buttons */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-baseweb="textarea"] {
            background-color: var(--vos-surface);
            color: var(--vos-ink);
            border-color: var(--vos-border);
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] input,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {
            color: var(--vos-ink);
        }
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        [role="listbox"] {
            background-color: var(--vos-surface);
            color: var(--vos-ink);
        }
        [role="option"] {
            color: var(--vos-ink);
        }
        [role="option"]:hover {
            background-color: #e6f4f4;
        }
        [data-baseweb="tag"] {
            background-color: #e6f4f4;
            color: #0f3340;
            border: 1px solid #99d5d6;
        }
        [data-testid="stExpander"] {
            background-color: var(--vos-surface);
            border: 1px solid var(--vos-border);
            border-radius: 10px;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {
            color: var(--vos-ink);
        }
        [data-testid="stForm"] {
            background-color: var(--vos-surface);
            border: 1px solid var(--vos-border);
            border-radius: 10px;
            padding: 1rem;
        }
        [data-testid="stAlert"] [data-testid="stAlertContainer"],
        [data-testid="stAlert"] [data-testid="stAlertContainer"] p,
        [data-testid="stAlert"] [data-testid="stAlertContainer"] strong {
            color: var(--vos-ink);
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"] {
            background-color: #e8f4f8;
            border-left: 4px solid #087e80;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"] {
            background-color: #fef6e6;
            border-left: 4px solid #b45309;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {
            background-color: #ecfdf5;
            border-left: 4px solid #047857;
        }
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {
            background-color: #fef2f2;
            border-left: 4px solid #b91c1c;
        }
        [data-testid="stDownloadButton"] button,
        [data-testid="stFormSubmitButton"] button,
        [data-testid="stBaseButton-secondary"] {
            background-color: var(--vos-surface);
            color: #0f3340;
            border: 1px solid var(--vos-primary);
            min-height: 40px;
            font-weight: 600;
        }
        [data-testid="stDownloadButton"] button p,
        [data-testid="stFormSubmitButton"] button p,
        [data-testid="stBaseButton-secondary"] p {
            color: #0f3340 !important;
        }
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stDownloadButton"] button:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            background-color: #e6f4f4;
            color: var(--vos-primary-dark);
            border-color: var(--vos-primary-dark);
        }
        [data-testid="stBaseButton-primary"] {
            background-color: var(--vos-primary);
            color: #ffffff;
            border: 1px solid var(--vos-primary-dark);
            min-height: 40px;
            font-weight: 600;
        }
        [data-testid="stBaseButton-primary"] p {
            color: #ffffff !important;
        }

        /* Accessible keyboard focus rings */
        button:focus-visible,
        a:focus-visible,
        input:focus-visible,
        select:focus-visible,
        textarea:focus-visible,
        [tabindex]:focus-visible,
        [role="radio"]:focus-visible,
        [role="tab"]:focus-visible {
            outline: 3px solid var(--vos-primary) !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 2px #ffffff, 0 0 0 5px var(--vos-primary) !important;
        }

        /* KPI cards: equal height, crisp contrast, never clip or ellipsis numbers */
        [data-testid="stMetric"] {
            background: var(--vos-surface);
            color: var(--vos-ink);
            padding: 14px 16px;
            border-radius: 10px;
            border: 1px solid #e2e8f0;
            border-top: 3px solid var(--vos-primary);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            height: 100%;
            box-sizing: border-box;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {
            color: var(--vos-muted) !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            color: #0f3340 !important;
            font-size: clamp(1.35rem, 2.2vw, 1.95rem) !important;
            font-weight: 700 !important;
            line-height: 1.15 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere !important;
        }
        [data-testid="stMetricDelta"] {
            color: #334e5c !important;
            background-color: #f1f5f9;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            font-size: 0.78rem !important;
        }

        /* KPI horizontal strips become responsive CSS grids at all breakpoints */
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
            display: grid !important;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)) !important;
            gap: 0.85rem !important;
            align-items: stretch !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
            width: 100% !important;
            min-width: 0 !important;
            max-width: 100% !important;
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
        }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] > div,
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stElementContainer"] {
            height: 100%;
        }

        /* Media, charts, tables, JSON never cause page-level horizontal overflow */
        [data-testid="stDataFrame"],
        [data-testid="stVegaLiteChart"],
        [data-testid="stArrowVegaLiteChart"],
        [data-testid="stJson"],
        iframe {
            max-width: 100% !important;
        }
        [data-testid="stJson"] {
            overflow-x: auto;
            background-color: var(--vos-surface);
            border: 1px solid var(--vos-border);
            border-radius: 8px;
            padding: 0.75rem;
        }

        /* Tablet layout (641px - 1024px) */
        @media (max-width: 1024px) and (min-width: 641px) {
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]):has(> [data-testid="stColumn"]:nth-child(5):last-child) {
                grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
                gap: 0.75rem !important;
            }
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]):has(> [data-testid="stColumn"]:nth-child(4):last-child) {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.75rem !important;
            }
            [data-testid="stExpander"]:not(:has([data-testid="stMetric"])) [data-testid="stHorizontalBlock"] {
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.75rem !important;
            }
            [data-testid="stExpander"]:not(:has([data-testid="stMetric"])) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 0 !important;
                max-width: 100% !important;
                flex: 1 1 auto !important;
            }
        }

        /* Stack multi-column charts, drilldowns, and forms cleanly at <= 900px (fixes 641-768px narrow column bug) */
        @media (max-width: 900px) {
            [data-testid="stHorizontalBlock"]:not(:has([data-testid="stMetric"])) {
                display: flex !important;
                flex-direction: column !important;
                gap: 0.75rem !important;
            }
            [data-testid="stHorizontalBlock"]:not(:has([data-testid="stMetric"])) > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 100% !important;
                max-width: 100% !important;
                flex: 1 1 100% !important;
            }
        }

        /* Re-enable 2x2 filter grid inside expanders on tablet portrait (641px - 900px) */
        @media (max-width: 900px) and (min-width: 641px) {
            [data-testid="stExpander"]:not(:has([data-testid="stMetric"])) [data-testid="stHorizontalBlock"] {
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.75rem !important;
            }
            [data-testid="stExpander"]:not(:has([data-testid="stMetric"])) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                min-width: 0 !important;
                max-width: 100% !important;
                flex: 1 1 auto !important;
            }
        }

        /* Mobile layout (<= 640px) */
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.875rem !important;
                padding-right: 0.875rem !important;
                padding-top: 2.75rem !important;
                padding-bottom: 2rem !important;
            }
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 0.625rem !important;
            }
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]):has(> [data-testid="stColumn"]:nth-child(5):last-child) > [data-testid="stColumn"]:first-child {
                grid-column: 1 / -1;
            }
            [data-testid="stMetric"] {
                padding: 10px 12px !important;
            }
            [data-testid="stMetricLabel"],
            [data-testid="stMetricLabel"] p {
                font-size: 0.78rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    active_art = active_artifacts_dir()
    if not (active_art / "feedback_enriched.csv").exists():
        st.error(f"Analytical artifacts not found in `{active_art}`. Run `python FULL_CODE/build.py --data data` or reset to the original dataset.")
        if active_art.resolve() != ART.resolve():
            if st.button("Reset to original dataset", key="missing_art_reset_btn"):
                _reset_to_original_dataset()
        st.stop()

    m_base, alerts_all, tax = load_artifacts(active_art, _artifacts_cache_token(active_art))
    m = attach_local_state(m_base, db_path=active_db_path())

    st.sidebar.title("◈ Voice of Store")
    # Preserve sidebar.radio[0] as the page navigation widget for integration tests.
    page = st.sidebar.radio("Workspace", PAGES)

    alert_counts_by_week = (
        alerts_all["as_of_week_start"].value_counts().to_dict() if not alerts_all.empty else {}
    )
    weeks_sorted = sorted(m["week_start"].unique(), reverse=True)
    week = st.sidebar.selectbox(
        "Reporting week",
        weeks_sorted,
        format_func=lambda x: (
            f"{pd.Timestamp(x):%d %b %Y}"
            + (
                f" ({alert_counts_by_week[pd.Timestamp(x).strftime('%Y-%m-%d')]} alert)"
                if alert_counts_by_week.get(pd.Timestamp(x).strftime("%Y-%m-%d"), 0) == 1
                else (
                    f" ({alert_counts_by_week[pd.Timestamp(x).strftime('%Y-%m-%d')]} alerts)"
                    if alert_counts_by_week.get(pd.Timestamp(x).strftime("%Y-%m-%d"), 0) > 1
                    else ""
                )
            )
        ),
    )
    region = st.sidebar.selectbox("Region", ["All regions"] + sorted(m["region"].dropna().unique().tolist()))

    scoped = m if region == "All regions" else m[m["region"].eq(region)]
    cur = scoped[scoped["week_start"].eq(week)]
    alerts_causal = causal_alerts_up_to(alerts_all, week)
    ff = alerts_causal[
        alerts_causal["as_of_week_start"].eq(pd.Timestamp(week).strftime("%Y-%m-%d"))
        & alerts_causal["store_id"].isin(scoped["store_id_resolved"].dropna().unique())
    ]

    week_end = pd.Timestamp(week) + pd.Timedelta(days=6)
    st.sidebar.markdown("---")
    ws = workflow_summary(db_path=active_db_path())
    st.sidebar.caption(
        f"**Window:** {pd.Timestamp(week):%d %b} – {week_end:%d %b %Y}\n\n"
        f"**Scoped records (week):** {len(cur):,}\n\n"
        f"**Workflow triaged:** {ws['total_workflow_items']}\n\n"
        f"**Human annotations:** {ws['human_corrections']}"
    )
    if region != "All regions":
        st.sidebar.caption("Note: records with unresolved stores are excluded from regional attribution; view them under 'All regions' → Needs Review.")

    st.sidebar.markdown("---")
    active_name = str(st.session_state.get("vos_dataset_name", "Original competition dataset"))
    active_key = str(st.session_state.get("vos_dataset_key", "original"))
    build_secs = st.session_state.get("vos_build_seconds")
    build_line = f"\n\n**Build time:** {float(build_secs):.2f}s" if build_secs is not None else ""
    st.sidebar.caption(f"**Active dataset:** {active_name}{build_line}")
    if active_key != "original" or active_art.resolve() != ART.resolve():
        if st.sidebar.button("Reset to original dataset", key="sidebar_reset_original_btn"):
            _reset_to_original_dataset()

    st.title(page)
    st.caption(
        f"Saffron Retail Group · {active_name} · Week of {pd.Timestamp(week):%d %b %Y} (through {week_end:%d %b %Y}) · {region}"
    )
    _render_dataset_manager()

    if page == "Executive overview":
        page_executive(scoped, cur, ff, alerts_causal, week, region, tax)
    elif page == "Emerging intelligence":
        page_emerging(m, scoped, ff, alerts_causal, week, tax)
    elif page == "Regional intelligence":
        page_regional(m, scoped, cur, ff, week, region, tax)
    elif page == "Store intelligence":
        page_store(m, scoped, alerts_causal, week, tax)
    elif page == "Department action centre":
        page_action_centre(scoped, cur, week, tax)
    elif page == "Needs Review":
        page_needs_review(scoped, cur, week, tax)
    elif page == "Feedback explorer":
        page_explorer(scoped, cur, week, tax)
    else:
        page_evaluation(total_rows=len(m))


if __name__ == "__main__":
    main()
