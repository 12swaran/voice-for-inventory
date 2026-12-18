"""Reference data, week arithmetic and the enriched master dataset (Phase 1 / Phase 2 outputs)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config  # noqa: F401  (puts FULL_CODE on the import path)
from timestamps import local_time

NON_ISSUE_PREFIX = "NI"
REF_FILES = ("store_master.csv", "issue_taxonomy.csv", "week_calendar.csv")

# Store identification confidence by method. Only "store_id" and "text_exact" can be cited as flag evidence
# (official evidence rule); fuzzy matches are kept for routing/reporting but never cited.
STORE_CONFIDENCE = {"store_id": 1.0, "text_exact": 0.9, "text_fuzzy": 0.6, "ambiguous": 0.0, "unresolved": 0.0}


def load_refs(data_dir: str | Path) -> dict:
    """Read every reference file from the folder that contains --feedback (competition rule 7)."""
    d = Path(data_dir)
    missing = [f for f in REF_FILES if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"reference file(s) {missing} not found next to the feedback file in {d}")
    sm = pd.read_csv(d / "store_master.csv", dtype={"store_id": str})
    tax = pd.read_csv(d / "issue_taxonomy.csv")
    cal = pd.read_csv(d / "week_calendar.csv")
    cal["week_start"] = pd.to_datetime(cal["week_start"])
    cal["week_end"] = pd.to_datetime(cal["week_end"])
    sm["locality"] = sm["store_name"].str.split(" ", n=2).str[2]
    return {"store_master": sm, "taxonomy": tax, "calendar": cal.sort_values("week_start").reset_index(drop=True)}


def monday_of(day) -> pd.Timestamp:
    ts = pd.Timestamp(day)
    return (ts - pd.Timedelta(days=ts.weekday())).normalize()


def calendar_start(refs: dict) -> pd.Timestamp:
    return monday_of(refs["calendar"]["week_start"].min())


def week_idx(dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    """0-based week index relative to the first calendar Monday (Monday..Sunday weeks)."""
    return ((pd.to_datetime(dates).dt.normalize() - start).dt.days // 7).to_numpy()


def operational_issue_ids(refs: dict) -> list[str]:
    tax = refs["taxonomy"]
    if "is_actionable_category" in tax.columns:
        ids = tax.loc[tax["is_actionable_category"].astype(int) == 1, "issue_type_id"]
    else:
        ids = tax.loc[~tax["issue_type_id"].str.startswith(NON_ISSUE_PREFIX), "issue_type_id"]
    return sorted(ids.astype(str).tolist())


def enrich(fb: pd.DataFrame, pred: pd.DataFrame, refs: dict) -> pd.DataFrame:
    """Master dataset: feedback + classifier output + taxonomy + store master + calendar week.

    Keeps the original feedback_id, original store_id and original text unchanged. `pred` is the output of
    vos_classifier ClassifierPipeline.classify (it already carries the store-resolution columns)."""
    keep_fb = [c for c in ["feedback_id", "channel", "created_at", "store_id", "rating", "text"] if c in fb.columns]
    m = fb[keep_fb].rename(columns={"store_id": "store_id_original_raw"}).merge(pred, on="feedback_id", how="inner", validate="1:1")
    m["created_at"] = local_time(m["created_at"])
    m["store_id_resolved"] = m["store_id_inferred"]
    m["store_method"] = m["store_source"]
    m["store_confidence"] = m["store_source"].map(STORE_CONFIDENCE).fillna(0.0)
    m["evidence_ok"] = m["store_evidence_ok"].astype(bool) & m["store_id_resolved"].notna()

    tax = refs["taxonomy"].rename(columns={"policy_severity_floor": "policy_floor"})
    tcols = [c for c in ["issue_type_id", "issue_type", "owner_function", "policy_floor", "is_actionable_category"] if c in tax.columns]
    m = m.drop(columns=[c for c in ("issue_type_name", "owner_function") if c in m.columns]).merge(tax[tcols], on="issue_type_id", how="left")

    sm = refs["store_master"]
    scols = ["store_id", "store_name", "locality", "region", "city", "format", "size_sqft", "avg_weekly_footfall"]
    m = m.merge(sm[scols].rename(columns={"store_id": "store_id_resolved"}), on="store_id_resolved", how="left")

    start = calendar_start(refs)
    m["week_index"] = week_idx(m["created_at"], start) + 1          # 1-based, like week_calendar.csv
    m["week_start"] = start + pd.to_timedelta((m["week_index"] - 1) * 7, unit="D")
    m["week_end"] = m["week_start"] + pd.Timedelta(days=6)
    m["is_operational"] = ~m["issue_type_id"].str.startswith(NON_ISSUE_PREFIX)
    return m
