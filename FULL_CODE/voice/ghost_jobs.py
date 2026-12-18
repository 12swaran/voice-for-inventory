"""Background investigations and a separate, in-memory detector demonstration."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from voice.ghost import configured_key, investigate
from voice.workflow import resolve_db_path

_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ghost")
_pending = {}
_lock = threading.RLock()


@dataclass
class Job:
    title: str
    activity: list = field(default_factory=list)
    current: str = "Waiting for an investigation slot"
    report: dict | None = None
    error: str = ""
    saved: bool = False
    demo_count: int = 0
    detected: bool = False
    cancelled: bool = False
    guided: bool = False
    preview: tuple[str, str] | None = None

    def emit(self, label, finding):
        if self.cancelled:
            raise InterruptedError
        self.current = label
        if finding is not None:
            self.activity.append((label, finding))
            self.current = ""
            # Only the demo pauses between checks. Show the measured result during the pause.
            if self.guided:
                time.sleep(0.75)
                if self.cancelled:
                    raise InterruptedError


def _db(path, token, report=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=2)
    try:
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS ghost_reports (token TEXT PRIMARY KEY, body TEXT NOT NULL)")
            if report is not None:
                conn.execute("INSERT OR REPLACE INTO ghost_reports VALUES (?, ?)", (token, json.dumps(report)))
                return
            row = conn.execute("SELECT body FROM ghost_reports WHERE token=?", (token,)).fetchone()
            return json.loads(row[0]) if row else None
    finally:
        conn.close()


def schedule(data, alert, dataset, db_path=None, *, refresh=False):
    """Single flight per warning, dataset revision and mode, including across UI reruns."""
    key = configured_key()
    path = resolve_db_path(db_path)
    identity = [str(path), dataset, alert["as_of_week_start"], alert["store_id"], alert["issue_type_id"],
                alert["evidence_feedback_ids"], bool(key), "ghost-v1"]
    token = hashlib.sha256(json.dumps(identity, default=str).encode()).hexdigest()
    with _lock:
        if token in _pending:
            return _pending[token]
        job = Job(str(alert["store_name"]))
        try:
            if not refresh:
                job.report = _db(path, token)
        except (sqlite3.Error, OSError, ValueError):
            pass
        if job.report:
            job.saved = True
            return job
        _pending[token] = job

    def work():
        try:
            report = investigate(data, alert, job.emit, key=key)
            try:
                _db(path, token, report)
                job.saved = True
            except (sqlite3.Error, OSError):
                pass
            job.report = report
        except Exception:
            job.error = "Could not verify this warning. Check its evidence and reprocess the dataset."
        finally:
            with _lock:
                _pending.pop(token, None)

    _pool.submit(work)
    return job


SAMPLES = (
    "The ice cream tubs were soft and dripping in the freezer",
    "Milk was warm in the dairy chiller today",
    "Frozen peas had thawed in the store freezer",
    "Dairy chiller is showing 14 degrees, curd sour",
    "Freezer not cooling. Ice cream melted again.",
    "Frozen chicken was soft in the freezer",
    "Shift check: chiller is not cooling, dairy warm",
    "Chiller reads 14 degrees, curd removed from display",
    "Night shift: ice cream tubs melted in freezer 3",
    "Dairy chiller warm. Moved milk out of display.",
    "Freezer 3 stopped cooling, frozen peas thawed.",
    "Chiller temperature high again this morning, milk is warm",
)


def _practice_stores(master, stores, baseline, week):
    """Prefer active stores with a quiet history and no current refrigeration complaint."""
    current = master.loc[master.week_start.eq(week)]
    busy = current.loc[current.issue_type_id.eq("IT10"), "store_id_resolved"]
    history = master.loc[master.issue_type_id.eq("IT10"), "store_id_resolved"].value_counts()
    counts = current.store_id_resolved.value_counts()
    sites = stores.loc[~stores.store_id.isin(busy) & ~stores.store_id.isin(baseline.store_id)].copy()
    sites["prior"] = sites.store_id.map(history).fillna(0)
    sites["activity"] = sites.store_id.map(counts).fillna(0)
    return sites.sort_values(["prior", "activity", "store_name"], ascending=[True, False, True])


def _practice_rows(week, store_id, prefix):
    return pd.DataFrame([
        dict(feedback_id=f"{prefix}{i:03}", channel="online_review" if i < 6 else "staff_shift_note",
             store_id=store_id, created_at=(week + pd.Timedelta(hours=9 + 12*i)).isoformat(),
             rating=1 if i < 6 else None, text=text)
        for i, text in enumerate(SAMPLES)
    ])


def simulate(job: Job, source: Path | None = None):
    """Run the real detector before and after adding messages to an in-memory copy."""
    from emerging.data import enrich, load_refs, monday_of
    from emerging.engine import MODEL, detect_from_predictions
    from timestamps import local_time
    from voice.dashboard_data import active_source_dir
    from vos_classifier.pipeline import ClassifierPipeline

    source = Path(source or active_source_dir())
    job.emit("Checking the active dataset", None)
    refs = load_refs(source)
    feedback = pd.read_csv(source / "feedback.csv", dtype={"store_id": str})
    week = monday_of(local_time(feedback.created_at).max())
    model = ClassifierPipeline.load(MODEL)
    pred = model.classify(feedback, source)
    baseline = detect_from_predictions(feedback, pred, refs, week)
    sites = _practice_stores(enrich(feedback, pred, refs), refs["store_master"], baseline, week)
    prefix = "DEMO-"
    ids = set(feedback.feedback_id)
    while any(f"{prefix}{i:03}" in ids for i in range(len(SAMPLES))):
        prefix += "X"

    # Retry only a few sites. The detector may suppress a recently flagged pair.
    for site in sites.head(3).itertuples():
        job.title = site.store_name
        job.demo_count = 0
        job.emit("Before simulation", f"No refrigeration warning at {site.store_name} · {week:%d %b %Y}")
        rows = _practice_rows(week, site.store_id, prefix)
        extra = []
        for label, group in (("Classify customer reviews", rows.iloc[:6]), ("Classify shift notes", rows.iloc[6:])):
            job.emit(label, None)
            extra.append(model.classify(group.reset_index(drop=True), source))
            job.demo_count += len(group)
            job.emit(label, f"{len(group)} simulated messages added")
        job.emit("Run the warning finder", None)
        combined = pd.concat([feedback, rows], ignore_index=True)
        predictions = pd.concat([pred, *extra], ignore_index=True)
        flags = detect_from_predictions(combined, predictions, refs, week)
        hit = flags[flags.store_id.eq(site.store_id) & flags.issue_type_id.eq("IT10")]
        if len(hit) != 1:
            job.emit("No new warning", f"Discarded the practice copy for {site.store_name}")
            continue
        alert = hit.iloc[0]
        cited = set(alert.evidence_feedback_ids.split(";"))
        if not cited.issubset(set(rows.feedback_id)):
            raise ValueError("Simulation evidence must come from practice messages")
        sample = rows[rows.feedback_id.isin(cited) & rows.channel.eq("staff_shift_note")]
        if not sample.empty:
            job.preview = (sample.iloc[0].feedback_id, sample.iloc[0].text)
        job.detected = True
        job.emit("Warning detected", f"Refrigeration at {site.store_name}")
        return investigate(enrich(combined, predictions, refs), alert, job.emit, simulated=True, key=configured_key())
    raise ValueError("No suitable store produced a new refrigeration warning")


def start_demo(source: Path):
    # Pin the chosen input folder before queuing work, even if the user switches datasets.
    job = Job("Choosing a practice store", guided=True)

    def run():
        try:
            job.report = simulate(job, source)
        except InterruptedError:
            return
        except Exception:
            job.error = ("Could not verify a new warning. Practice needs an available dataset with "
                         "enough history and a store without a current refrigeration issue.")
    _pool.submit(run)
    return job
