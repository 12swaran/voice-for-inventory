"""Separate local persistence for optional human annotations and workflow status.

Stores operator triage status and optional human corrections in SQLite under
FULL_CODE/local_state/workflow.db. Never modifies official predictions,
submissions, or classifier training inputs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "local_state" / "workflow.db"

WORKFLOW_STATUSES = ("open", "acknowledged", "in_progress", "resolved", "dismissed")
STATUS_LABELS = {
    "unassigned": "Unassigned",
    "open": "Open",
    "acknowledged": "Acknowledged",
    "in_progress": "In Progress",
    "resolved": "Resolved",
    "dismissed": "Dismissed",
}
SEVERITIES = ("low", "medium", "high", "critical")


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve SQLite state path, honouring VOS_WORKFLOW_DB for isolated runs/tests."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("VOS_WORKFLOW_DB", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def dataset_db_path(dataset_key: str | None) -> Path | None:
    """Return a dataset-scoped SQLite path, or None to use the default/env DB."""
    if os.environ.get("VOS_WORKFLOW_DB", "").strip():
        return None
    key = (dataset_key or "").strip()
    if not key or key == "original":
        return None
    if "/" in key or "\\" in key or ".." in key:
        raise ValueError(f"Invalid dataset_key: {dataset_key!r}")
    return Path(__file__).resolve().parents[1] / "local_state" / "datasets" / key / "workflow.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: str | Path | None = None) -> Path:
    """Create local workflow and human-correction tables if missing."""
    path = resolve_db_path(db_path)
    with _connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS workflow_items (
                item_key TEXT PRIMARY KEY,
                item_type TEXT NOT NULL,
                feedback_id TEXT,
                as_of_week_start TEXT,
                store_id TEXT,
                issue_type_id TEXT,
                status TEXT NOT NULL,
                owner TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                updated_by TEXT NOT NULL DEFAULT 'Reviewer',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS human_corrections (
                feedback_id TEXT PRIMARY KEY,
                official_issue_type_id TEXT NOT NULL,
                official_severity TEXT NOT NULL,
                official_actionable INTEGER NOT NULL,
                corrected_issue_type_id TEXT NOT NULL,
                corrected_severity TEXT NOT NULL,
                corrected_actionable INTEGER NOT NULL,
                corrected_store_id TEXT,
                correction_reason TEXT NOT NULL DEFAULT '',
                reviewer TEXT NOT NULL DEFAULT 'Reviewer',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workflow_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                item_key TEXT NOT NULL,
                actor TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
    return path


def feedback_item_key(feedback_id: str) -> str:
    """Canonical workflow key for a feedback record."""
    return f"fb:{feedback_id}"


def alert_item_key(as_of_week_start: str, store_id: str, issue_type_id: str) -> str:
    """Canonical workflow key for an emerging-issue alert."""
    return f"alert:{as_of_week_start}:{store_id}:{issue_type_id}"


def upsert_workflow_status(
    item_key: str,
    status: str,
    *,
    item_type: str = "feedback",
    owner: str = "",
    notes: str = "",
    updated_by: str = "Reviewer",
    feedback_id: str | None = None,
    as_of_week_start: str | None = None,
    store_id: str | None = None,
    issue_type_id: str | None = None,
    db_path: str | Path | None = None,
) -> dict:
    """Insert or update operator workflow state for a feedback record or alert."""
    if status not in WORKFLOW_STATUSES:
        raise ValueError(f"Invalid workflow status {status!r}; expected one of {WORKFLOW_STATUSES}")
    if item_type not in ("feedback", "alert"):
        raise ValueError(f"Invalid item_type {item_type!r}; expected 'feedback' or 'alert'")

    now = _utc_now()
    clean_owner = (owner or "").strip()
    clean_notes = (notes or "").strip()
    clean_actor = (updated_by or "Reviewer").strip() or "Reviewer"

    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workflow_items (
                item_key, item_type, feedback_id, as_of_week_start, store_id,
                issue_type_id, status, owner, notes, updated_by, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_key) DO UPDATE SET
                item_type = excluded.item_type,
                feedback_id = excluded.feedback_id,
                as_of_week_start = excluded.as_of_week_start,
                store_id = excluded.store_id,
                issue_type_id = excluded.issue_type_id,
                status = excluded.status,
                owner = excluded.owner,
                notes = excluded.notes,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (
                item_key,
                item_type,
                feedback_id,
                as_of_week_start,
                store_id,
                issue_type_id,
                status,
                clean_owner,
                clean_notes,
                clean_actor,
                now,
            ),
        )
        payload = {
            "item_type": item_type,
            "status": status,
            "owner": clean_owner,
            "notes": clean_notes,
        }
        conn.execute(
            """
            INSERT INTO workflow_audit_log (event_type, item_key, actor, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("workflow_status", item_key, clean_actor, json.dumps(payload, ensure_ascii=False), now),
        )

    return {
        "item_key": item_key,
        "item_type": item_type,
        "feedback_id": feedback_id,
        "as_of_week_start": as_of_week_start,
        "store_id": store_id,
        "issue_type_id": issue_type_id,
        "status": status,
        "owner": clean_owner,
        "notes": clean_notes,
        "updated_by": clean_actor,
        "updated_at": now,
    }


def get_workflow_status(item_key: str, db_path: str | Path | None = None) -> dict | None:
    """Fetch a single workflow record by item_key, or None if not yet triaged."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM workflow_items WHERE item_key = ?", (item_key,)).fetchone()
    return dict(row) if row is not None else None


def get_workflow_statuses(item_type: str | None = None, db_path: str | Path | None = None) -> pd.DataFrame:
    """Fetch all persisted workflow status rows (optionally filtered by item_type)."""
    init_db(db_path)
    cols = [
        "item_key",
        "item_type",
        "feedback_id",
        "as_of_week_start",
        "store_id",
        "issue_type_id",
        "status",
        "owner",
        "notes",
        "updated_by",
        "updated_at",
    ]
    with _connect(db_path) as conn:
        if item_type is not None:
            rows = conn.execute(
                "SELECT * FROM workflow_items WHERE item_type = ? ORDER BY updated_at DESC",
                (item_type,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM workflow_items ORDER BY updated_at DESC").fetchall()
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def upsert_human_correction(
    feedback_id: str,
    *,
    official_issue_type_id: str,
    official_severity: str,
    official_actionable: int | bool,
    corrected_issue_type_id: str,
    corrected_severity: str,
    corrected_actionable: int | bool,
    corrected_store_id: str | None = None,
    correction_reason: str = "",
    reviewer: str = "Reviewer",
    db_path: str | Path | None = None,
) -> dict:
    """Record an optional human annotation separately from official model predictions."""
    if corrected_severity not in SEVERITIES:
        raise ValueError(f"Invalid corrected_severity {corrected_severity!r}; expected one of {SEVERITIES}")
    act_val = int(bool(int(corrected_actionable)))
    off_act = int(bool(int(official_actionable)))
    clean_store = corrected_store_id.strip() if isinstance(corrected_store_id, str) and corrected_store_id.strip() else None
    clean_reason = (correction_reason or "").strip()
    clean_reviewer = (reviewer or "Reviewer").strip() or "Reviewer"
    now = _utc_now()

    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO human_corrections (
                feedback_id, official_issue_type_id, official_severity, official_actionable,
                corrected_issue_type_id, corrected_severity, corrected_actionable,
                corrected_store_id, correction_reason, reviewer, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(feedback_id) DO UPDATE SET
                official_issue_type_id = excluded.official_issue_type_id,
                official_severity = excluded.official_severity,
                official_actionable = excluded.official_actionable,
                corrected_issue_type_id = excluded.corrected_issue_type_id,
                corrected_severity = excluded.corrected_severity,
                corrected_actionable = excluded.corrected_actionable,
                corrected_store_id = excluded.corrected_store_id,
                correction_reason = excluded.correction_reason,
                reviewer = excluded.reviewer,
                updated_at = excluded.updated_at
            """,
            (
                feedback_id,
                official_issue_type_id,
                official_severity,
                off_act,
                corrected_issue_type_id,
                corrected_severity,
                act_val,
                clean_store,
                clean_reason,
                clean_reviewer,
                now,
            ),
        )
        payload = {
            "official": {
                "issue_type_id": official_issue_type_id,
                "severity": official_severity,
                "actionable": off_act,
            },
            "corrected": {
                "issue_type_id": corrected_issue_type_id,
                "severity": corrected_severity,
                "actionable": act_val,
                "store_id": clean_store,
            },
            "reason": clean_reason,
        }
        conn.execute(
            """
            INSERT INTO workflow_audit_log (event_type, item_key, actor, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "human_correction",
                feedback_item_key(feedback_id),
                clean_reviewer,
                json.dumps(payload, ensure_ascii=False),
                now,
            ),
        )

    return {
        "feedback_id": feedback_id,
        "official_issue_type_id": official_issue_type_id,
        "official_severity": official_severity,
        "official_actionable": off_act,
        "corrected_issue_type_id": corrected_issue_type_id,
        "corrected_severity": corrected_severity,
        "corrected_actionable": act_val,
        "corrected_store_id": clean_store,
        "correction_reason": clean_reason,
        "reviewer": clean_reviewer,
        "updated_at": now,
    }


def delete_human_correction(
    feedback_id: str,
    *,
    reviewer: str = "Reviewer",
    db_path: str | Path | None = None,
) -> bool:
    """Remove an optional human correction row while logging the deletion."""
    init_db(db_path)
    now = _utc_now()
    clean_reviewer = (reviewer or "Reviewer").strip() or "Reviewer"
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM human_corrections WHERE feedback_id = ?", (feedback_id,))
        deleted = cur.rowcount > 0
        if deleted:
            conn.execute(
                """
                INSERT INTO workflow_audit_log (event_type, item_key, actor, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("correction_cleared", feedback_item_key(feedback_id), clean_reviewer, "{}", now),
            )
    return deleted


def get_human_corrections(db_path: str | Path | None = None) -> pd.DataFrame:
    """Fetch all persisted human correction annotations."""
    init_db(db_path)
    cols = [
        "feedback_id",
        "official_issue_type_id",
        "official_severity",
        "official_actionable",
        "corrected_issue_type_id",
        "corrected_severity",
        "corrected_actionable",
        "corrected_store_id",
        "correction_reason",
        "reviewer",
        "updated_at",
    ]
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM human_corrections ORDER BY updated_at DESC").fetchall()
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def get_audit_log(limit: int = 200, db_path: str | Path | None = None) -> pd.DataFrame:
    """Fetch recent workflow and human-annotation audit events."""
    init_db(db_path)
    cols = ["id", "event_type", "item_key", "actor", "payload_json", "created_at"]
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM workflow_audit_log ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def attach_local_state(df: pd.DataFrame, db_path: str | Path | None = None) -> pd.DataFrame:
    """Attach workflow status and human annotations as separate overlay columns.

    Official model columns (issue_type_id, severity, actionable, store_id_resolved)
    are never modified.
    """
    out = df.copy()
    wf = get_workflow_statuses(item_type="feedback", db_path=db_path)
    hc = get_human_corrections(db_path=db_path)

    if wf.empty:
        out["workflow_status"] = "unassigned"
        out["workflow_owner"] = ""
        out["workflow_notes"] = ""
        out["workflow_updated_at"] = ""
    else:
        wf_map = wf.drop_duplicates("feedback_id").rename(
            columns={
                "status": "workflow_status",
                "owner": "workflow_owner",
                "notes": "workflow_notes",
                "updated_at": "workflow_updated_at",
            }
        )[["feedback_id", "workflow_status", "workflow_owner", "workflow_notes", "workflow_updated_at"]]
        out = out.merge(wf_map, on="feedback_id", how="left")
        out["workflow_status"] = out["workflow_status"].fillna("unassigned")
        out["workflow_owner"] = out["workflow_owner"].fillna("")
        out["workflow_notes"] = out["workflow_notes"].fillna("")
        out["workflow_updated_at"] = out["workflow_updated_at"].fillna("")

    if hc.empty:
        out["has_human_correction"] = False
        out["human_issue_type_id"] = pd.NA
        out["human_severity"] = pd.NA
        out["human_actionable"] = pd.NA
        out["human_store_id"] = pd.NA
        out["human_correction_reason"] = ""
        out["human_reviewer"] = ""
    else:
        hc_map = hc.drop_duplicates("feedback_id").rename(
            columns={
                "corrected_issue_type_id": "human_issue_type_id",
                "corrected_severity": "human_severity",
                "corrected_actionable": "human_actionable",
                "corrected_store_id": "human_store_id",
                "correction_reason": "human_correction_reason",
                "reviewer": "human_reviewer",
            }
        )[[
            "feedback_id",
            "human_issue_type_id",
            "human_severity",
            "human_actionable",
            "human_store_id",
            "human_correction_reason",
            "human_reviewer",
        ]]
        out = out.merge(hc_map, on="feedback_id", how="left")
        out["has_human_correction"] = out["human_issue_type_id"].notna()
        out["human_correction_reason"] = out["human_correction_reason"].fillna("")
        out["human_reviewer"] = out["human_reviewer"].fillna("")

    return out


def workflow_summary(db_path: str | Path | None = None) -> dict:
    """Return summary counts of local workflow statuses and human corrections."""
    wf = get_workflow_statuses(db_path=db_path)
    hc = get_human_corrections(db_path=db_path)
    status_counts = {s: 0 for s in WORKFLOW_STATUSES}
    if not wf.empty:
        for k, v in wf["status"].value_counts().items():
            if k in status_counts:
                status_counts[k] = int(v)
    return {
        "total_workflow_items": int(len(wf)),
        "feedback_workflow_items": int((wf["item_type"] == "feedback").sum()) if not wf.empty else 0,
        "alert_workflow_items": int((wf["item_type"] == "alert").sum()) if not wf.empty else 0,
        "status_counts": status_counts,
        "human_corrections": int(len(hc)),
    }
