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

from voice.datasets import resolve_original_data_dir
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


DEMO_WEEK = pd.Timestamp("2026-09-21")
DEMO_STORE = "ST-001JY"
DEMO_NAME = "Saffron Market Gariahat"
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


def simulate(job, source=None):
    """Reclassify a fresh snapshot and pass both versions through the competition algorithm."""
    from emerging.data import enrich, load_refs
    from emerging.engine import MODEL, detect_from_predictions
    from timestamps import local_time
    from vos_classifier.pipeline import ClassifierPipeline

    source = Path(source or resolve_original_data_dir())
    job.emit("Checking the original week", None)
    refs = load_refs(source)
    feedback = pd.read_csv(source / "feedback.csv", dtype={"store_id": str})
    feedback = feedback[local_time(feedback.created_at).lt(DEMO_WEEK + pd.Timedelta(days=7))].reset_index(drop=True)
    model = ClassifierPipeline.load(MODEL)
    pred = model.classify(feedback, source)

    def flagged(frame, predictions):
        flags = detect_from_predictions(frame, predictions, refs, DEMO_WEEK)
        return flags[flags.store_id.eq(DEMO_STORE) & flags.issue_type_id.eq("IT10")]

    if not flagged(feedback, pred).empty:
        raise ValueError("Baseline already has a warning")
    job.emit("Original week", "No refrigeration warning at Gariahat")
    for start, source_type in [(0, "online_review"), (6, "staff_shift_note")]:
        label = "Classify customer reviews" if start == 0 else "Classify shift notes"
        job.emit(label, None)
        rows = pd.DataFrame([dict(feedback_id=f"DEMO-{i:03}", channel=source_type, store_id=DEMO_STORE,
                                  created_at=(DEMO_WEEK + pd.Timedelta(hours=9 + 12*i)).isoformat(),
                                  rating=1 if start == 0 else None, text=SAMPLES[i]) for i in range(start, start + 6)])
        extra = model.classify(rows, source)
        feedback = pd.concat([feedback, rows], ignore_index=True)
        pred = pd.concat([pred, extra], ignore_index=True)
        job.demo_count += len(rows)
        job.emit(label, f"{len(rows)} simulated messages added")
    job.emit("Run the warning finder", None)
    flags = flagged(feedback, pred)
    if len(flags) != 1:
        raise ValueError("No new warning detected")
    job.detected = True
    job.emit("Warning detected", "Refrigeration at Gariahat")
    master = enrich(feedback, pred, refs)
    cited = flags.iloc[0].evidence_feedback_ids.split(";")
    sample = master[master.feedback_id.isin(cited) & master.channel.eq("staff_shift_note")]
    if not sample.empty:
        job.preview = (sample.iloc[0].feedback_id, sample.iloc[0].text)
    return investigate(master, flags.iloc[0], job.emit, simulated=True, key=configured_key())


def start_demo():
    job = Job(DEMO_NAME, guided=True)

    def run():
        try:
            job.report = simulate(job)
        except Exception:
            job.error = "Simulation could not verify a new warning. Check that the original competition data and saved model are available."
    _pool.submit(run)
    return job
