"""JSON for the dashboard's doing pages: Ask Zenvo, Try it, For judges, corrections and Ghost Manager.

Long jobs (processing a dataset, Ghost Manager investigations) run in the background; the page asks for their
progress every half second.
"""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from api.dashboard import base_data, view
from voice import dashboard_data as dd
from voice.assistant import AskContext, available_providers
from voice.assistant import ask as ask_zenvo
from voice.datasets import (
    REQUIRED_FILES,
    extract_dataset_zip,
    list_processed_datasets,
    process_dataset,
    resolve_original_data_dir,
    validate_dataset_dir,
)
from voice.escalation import escalation_rule, load_evidence, precision_statement
from voice.ghost import TOOLS, configured_key
from voice.ghost_jobs import schedule, start_demo
from voice.ghost_report import download_html
from voice.lab import (
    CHANNELS,
    classify_one,
    classify_table,
    official_command,
    read_feedback_csv,
    run_detector,
    same_flags,
)
from voice.workflow import (
    delete_human_correction,
    get_audit_log,
    get_human_corrections,
    upsert_human_correction,
    workflow_summary,
)

router = APIRouter(prefix="/api")


# ----------------------------------------------------------------------------------------------------------------------
# Ask Zenvo
# ----------------------------------------------------------------------------------------------------------------------
ASK_ERRORS = {
    "not_set_up": "Ask Zenvo is not connected to an AI on this computer yet. Whoever set up the website should create a "
                  "free key at aistudio.google.com and paste it after GEMINI_API_KEY= in the private file FULL_CODE/.env, "
                  "then ask again.",
    "bad_key": "The AI service refused the key on this computer. Check the GEMINI_API_KEY line in the private file "
               "FULL_CODE/.env: it must be copied exactly and not deleted in Google AI Studio.",
    "no_internet": "Ask Zenvo needs the internet and could not reach the AI service. Check the connection and try again. "
                   "The rest of the website still works without the internet.",
    "busy": "Too many questions in the last minute. Wait a minute and ask again.",
    "limit": "The free limit of questions for today is used up. It resets tomorrow. Saved answers to questions asked "
             "before still work.",
    "refused": "The AI would not answer that. Try asking about stores, problems, warnings or messages.",
    "failed": "Something went wrong while asking the AI. Try again.",
}
ASK_SENT_TO = {"Gemini": "Google (Gemini)", "Claude": "Anthropic (Claude)"}
ASK_EXAMPLES = ["What should I fix first this week?", "What is going wrong at Saffron Express Baner?",
                "Which region has the most urgent complaints?", "Are hygiene complaints getting worse?"]
providers_override = None          # tests put fake AI services here


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=40)
    week: str | None = None
    region: str | None = None


def _chain():
    return available_providers() if providers_override is None else providers_override


@router.get("/ask/info")
def ask_info() -> dict:
    chain = _chain()
    online = [ASK_SENT_TO[p.name] for p in chain if p.name in ASK_SENT_TO]
    if online:
        privacy = (f"Questions, and the counts and customer messages needed to answer them, are sent to {online[0]} online. "
                   "Everything else on this website stays on this computer.")
    elif chain:
        privacy = "Answers come from an AI running on this computer. Nothing is sent online."
    else:
        privacy = ""
    return {"ready": bool(chain), "privacy": privacy, "examples": ASK_EXAMPLES,
            "not_set_up": None if chain else ASK_ERRORS["not_set_up"]}


@router.post("/ask")
def ask(q: Question) -> dict:
    v = view(q.week, q.region)
    data_id = str(pd.util.hash_pandas_object(v.m[["feedback_id", "issue_type_id", "severity", "store_id_resolved"]], index=False).sum())
    ctx = AskContext(m=v.m, alerts=v.alerts, week=v.week, region=v.region, data_id=data_id)
    history = [{"role": t.role, "content": t.content} for t in q.history][-12:]
    reply = ask_zenvo(q.question.strip(), history, ctx, providers=_chain())
    if reply.error:
        return {"error": reply.error, "error_text": ASK_ERRORS.get(reply.error, ASK_ERRORS["failed"])}
    ids = list(dict.fromkeys(reply.evidence or []))
    found = v.m[v.m["feedback_id"].isin(ids)]
    return {"text": reply.text, "note": reply.note, "saved": reply.saved, "provider": reply.provider,
            "evidence": dd.messages_json(dd.sort_most_urgent(found).head(60)), "evidence_total": len(found)}


# ----------------------------------------------------------------------------------------------------------------------
# Corrections made by a person
# ----------------------------------------------------------------------------------------------------------------------
class Correction(BaseModel):
    feedback_id: str
    problem_id: str
    severity: Literal["critical", "high", "medium", "low"]
    actionable: Literal[0, 1]
    store_id: str = ""
    reason: str = Field("", max_length=500)
    reviewer: str = Field("Reviewer", max_length=80)


@router.get("/taxonomy")
def taxonomy() -> dict:
    _, _, tax, _ = base_data()
    return {"problems": [{"value": r.issue_type_id, "label": r.issue_type} for r in tax.itertuples()],
            "severities": [{"value": s, "label": dd.urgency_words(s)} for s in dd.SEVERITY_ORDER]}


@router.post("/corrections")
def save_correction(c: Correction) -> dict:
    m, _, _, _ = base_data()
    row = m[m["feedback_id"].eq(c.feedback_id)]
    if row.empty:
        raise HTTPException(404, "No message with that reference.")
    r = row.iloc[0]
    upsert_human_correction(
        c.feedback_id, official_issue_type_id=str(r["issue_type_id"]), official_severity=str(r["severity"]),
        official_actionable=int(r["actionable"]), corrected_issue_type_id=c.problem_id, corrected_severity=c.severity,
        corrected_actionable=c.actionable, corrected_store_id=c.store_id, correction_reason=c.reason,
        reviewer=c.reviewer or "Reviewer", db_path=dd.active_db_path())
    return {"ok": True}


@router.delete("/corrections/{feedback_id}")
def clear_correction(feedback_id: str, reviewer: str = "Reviewer") -> dict:
    delete_human_correction(feedback_id, reviewer=reviewer, db_path=dd.active_db_path())
    return {"ok": True}


# ----------------------------------------------------------------------------------------------------------------------
# Try it: one complaint, a whole file
# ----------------------------------------------------------------------------------------------------------------------
class Complaint(BaseModel):
    text: str = Field(max_length=10_000)
    channel: Literal[CHANNELS] | None = None
    store_id: str | None = Field(None, max_length=40)
    rating: int | None = Field(None, ge=1, le=5)


def _source() -> Path:
    src = dd.active_source_dir()
    if not (src / "store_master.csv").is_file():
        raise HTTPException(409, f"The dataset folder is no longer available: {src}. Choose another dataset first.")
    return src


@router.get("/try/options")
def try_options() -> dict:
    src = _source()
    stores = pd.read_csv(src / "store_master.csv", dtype={"store_id": str}).sort_values("store_name")
    return {"channels": [{"value": c, "label": dd.CHANNEL_LABELS.get(c, c)} for c in CHANNELS],
            "stores": [{"value": r.store_id, "label": r.store_name} for r in stores.itertuples()]}


@router.post("/try/classify")
def try_classify(c: Complaint) -> dict:
    try:
        r = classify_one(c.text, _source(), channel=c.channel, store_id=c.store_id, rating=c.rating)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    why = r["explanation"]
    return {
        "problem": str(r["issue_type_name"]), "severity": str(r["severity"]), "urgency": dd.urgency_words(r["severity"]),
        "team": str(r["owner_function"]), "actionable": bool(int(r["actionable"])),
        "store": str(r["store_name"]) if pd.notna(r["store_name"]) else None, "check": bool(r["review_required"]),
        "check_reason": dd._clean(r["review_reason"]) or "", "next_step": str(r["recommended_action"]),
        "why_severity": why["severity_reason"], "why_actionable": why["actionable_reason"],
        "words": list(why["influential_words"]),
        "candidates": [{"code": x["issue_type_id"], "problem": x["issue_type"], "score": round(float(x["score"]), 3)} for x in why["candidates"]],
        "margin": round(float(r["issue_margin"]), 3), "review_below": dd.review_margin(),
        "language": dd.LANG_NAMES.get(r["lang"], str(r["lang"])),
    }


@router.post("/try/file")
async def try_file(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if len(raw) > 20_000_000:
        raise HTTPException(413, "The file is larger than 20 MB.")
    try:
        res = classify_table(read_feedback_csv(raw), _source())
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e)) from e
    rows = res.head(500)
    return {
        "counts": {"total": len(res), "actionable": int(res["actionable"].sum()),
                   "serious": int(res["severity"].isin(["high", "critical"]).sum()), "check": int(res["review_required"].sum())},
        "rows": [{"text": str(r.text), "problem": str(r.issue_type_name), "severity": str(r.severity), "urgency": dd.urgency_words(r.severity),
                  "actionable": bool(int(r.actionable)), "store": str(r.store_name) if pd.notna(r.store_name) else None,
                  "team": str(r.owner_function), "check_reason": dd._clean(r.review_reason) or "", "next_step": str(r.recommended_action)}
                 for r in rows.itertuples()],
        "csv": res.to_csv(index=False),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Using different data
# ----------------------------------------------------------------------------------------------------------------------
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _validation_json(val: dict) -> dict:
    preview = val.get("preview")
    return {"ok": bool(val["ok"]), "hash": val.get("dataset_hash"), "errors": list(val.get("errors", [])),
            "warnings": list(val.get("warnings", [])), "summary": json.loads(json.dumps(val.get("summary") or {}, default=str)),
            "files": json.loads(json.dumps(val.get("files") or [], default=str)),
            "preview": dd.records(preview) if isinstance(preview, pd.DataFrame) else []}


@router.get("/datasets")
def datasets() -> dict:
    active = dd.active_dataset()
    return {"active": {k: active[k] for k in ("dataset_key", "dataset_name", "source_dir", "build_seconds", "dataset_hash")},
            "processed": [{"key": d["dataset_key"], "name": d["dataset_name"], "rows": d.get("rows"), "created_at": d.get("created_at")}
                          for d in list_processed_datasets() if d.get("dataset_key") != active["dataset_key"]],
            "original_dir": str(resolve_original_data_dir()), "required": list(REQUIRED_FILES),
            "can_reset": (dd.ART / "feedback_enriched.csv").is_file(),
            "can_rebuild": all((resolve_original_data_dir() / name).is_file() for name in REQUIRED_FILES)}


class Folder(BaseModel):
    path: str = Field(min_length=1, max_length=1000)


@router.post("/datasets/check")
def check_folder(f: Folder) -> dict:
    folder = Path(f.path).expanduser()
    return {"dir": str(folder), "name": folder.name or "Alternative dataset", "validation": _validation_json(validate_dataset_dir(folder))}


@router.post("/datasets/upload")
async def upload_zip(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    try:
        folder = extract_dataset_zip(raw, file.filename or "dataset.zip")
    except Exception as e:  # noqa: BLE001 - every reason is shown to the person
        raise HTTPException(422, f"The ZIP could not be opened: {e}") from e
    return {"dir": str(folder), "name": Path(file.filename or "Uploaded dataset").stem,
            "validation": _validation_json(validate_dataset_dir(folder))}


class Process(BaseModel):
    dir: str | None = None
    name: str = Field("", max_length=120)
    original: bool = False


def _start_job(work) -> str:
    job_id = uuid.uuid4().hex[:12]
    state = {"fraction": 0.0, "message": "Starting…", "done": False, "error": None}
    with _jobs_lock:
        _jobs[job_id] = state

    def progress(fraction: float, message: str) -> None:
        state["fraction"], state["message"] = min(max(float(fraction), 0.0), 1.0), str(message)

    def run():
        try:
            work(progress)
            state["fraction"], state["message"] = 1.0, "Done"
        except Exception as e:  # noqa: BLE001
            state["error"] = f"Processing failed: {e}"
        finally:
            state["done"] = True
    threading.Thread(target=run, daemon=True, name=f"dataset-{job_id}").start()
    return job_id


def _investigate_all() -> None:
    """After new data opens, start a Ghost Manager investigation for every warning in the background."""
    try:
        m, alerts, _, art = base_data()
        revision = dd.cache_token(art)
        for alert in alerts.sort_values("as_of_week_start", ascending=False).to_dict("records"):
            schedule(m, alert, revision, dd.active_db_path())
    except Exception:  # noqa: BLE001 - investigations are optional
        pass


@router.post("/datasets/process")
def process(p: Process) -> dict:
    folder = resolve_original_data_dir() if p.original else Path(p.dir or "")
    if not p.original and not folder.is_dir():
        raise HTTPException(422, "Choose a folder or a ZIP first.")
    name = p.name.strip() or ("Original competition dataset" if p.original else folder.name or "Alternative dataset")

    def work(progress):
        meta = process_dataset(folder, dataset_name=name, is_original=p.original, progress_cb=progress)
        dd.set_active_dataset(meta)
        _investigate_all()
    return {"job": _start_job(work)}


@router.post("/first-build")
def first_build() -> dict:
    """Process the original dataset the first time the website runs on a computer."""
    from voice.backend import build
    src = resolve_original_data_dir()
    missing = [f for f in REQUIRED_FILES if not (src / f).is_file()]
    if missing:
        raise HTTPException(409, f"Put the official CSV files in {dd.BASE.parent / 'data'} first. Missing: {', '.join(missing)}")

    def work(progress):
        build(src, dd.ART, write_submission=False, progress_cb=progress)
        _investigate_all()
    return {"job": _start_job(work)}


@router.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    state = _jobs.get(job_id)
    if state is None:
        raise HTTPException(404, "No such job.")
    return dict(state)


class Open(BaseModel):
    key: str


@router.post("/datasets/open")
def open_dataset(o: Open) -> dict:
    hit = [d for d in list_processed_datasets() if d.get("dataset_key") == o.key]
    if not hit:
        raise HTTPException(404, "That dataset is not on this computer any more.")
    dd.set_active_dataset(hit[0])
    return {"ok": True}


@router.post("/datasets/reset")
def reset_dataset() -> dict:
    dd.set_active_dataset(None)
    return {"ok": True}


# ----------------------------------------------------------------------------------------------------------------------
# For judges
# ----------------------------------------------------------------------------------------------------------------------
@router.get("/lab/detector")
def detector_info(week: str | None = None) -> dict:
    v = view(week, None)
    first, last = v.m["week_start"].min(), v.m["week_start"].max() + pd.Timedelta(days=6)
    sample = pd.to_datetime(v.alerts["as_of_week_start"]).min() if not v.alerts.empty else None
    src = dd.active_source_dir()
    return {"first_day": f"{first:%Y-%m-%d}", "last_day": f"{last:%Y-%m-%d}", "default": f"{v.week:%Y-%m-%d}",
            "sample": None if sample is None else f"{sample:%Y-%m-%d}",
            "command": official_command(src / "feedback.csv", f"{v.week:%Y-%m-%d}", "flags.csv")}


class DetectorRun(BaseModel):
    day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


@router.post("/lab/detector")
def detector_run(d: DetectorRun) -> dict:
    m, alerts, tax, _ = base_data()
    try:
        day = pd.Timestamp(d.day)
    except ValueError:
        raise HTTPException(422, f"{d.day} is not a real date.") from None
    monday = day - pd.Timedelta(days=day.weekday())
    try:
        run = run_detector(dd.active_source_dir(), day.date())
    except OSError as e:
        raise HTTPException(500, f"Could not run the detector. {e}") from e
    out = {"ok": run["ok"], "monday": f"{monday:%d %b}", "sunday": f"{monday + pd.Timedelta(days=6):%d %b %Y}",
           "command": run["command"], "log": run["log"] or "(no output)", "seconds": run["seconds"]}
    if not run["ok"]:
        return out
    saved = alerts[alerts["as_of_week_start"].eq(f"{monday:%Y-%m-%d}")]
    names = dict(zip(tax["issue_type_id"], tax["issue_type"]))
    by_id = m.set_index("feedback_id")
    flags = []
    for f in run["flags"].to_dict("records"):
        ids = [i for i in str(f["evidence_feedback_ids"]).split(";") if i in by_id.index]
        ev = by_id.loc[ids].reset_index()
        flags.append({"problem": names.get(f["issue_type_id"], f["issue_type_id"]),
                      "store": str(ev["store_name"].iloc[0]) if len(ev) else str(f["store_id"]),
                      "score": round(float(f["confidence"]), 3), "evidence": dd.messages_json(ev)})
    return {**out, "matches": bool(same_flags(saved, run["flags"])), "flags": flags, "csv": run["csv"],
            "file_name": f"flags_{monday:%Y-%m-%d}.csv"}


@router.get("/lab/scores")
def scores() -> dict:
    val, oof, sim, safety = (load_evidence(n) for n in ("validation", "score_oof", "detector_simulation", "safety_word_audit"))
    path = dd.active_artifacts_dir() / "score.json"
    sc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    sev = val["severity"]
    rows = [("Held-out weeks 11–13", val["n"], val["precision_statement"]), ("Out-of-fold, weeks 1–13", oof["labelled_rows"], oof["precision_statement"])]
    if sc:
        rows.append(("In-sample (not a generalisation estimate)", sc["n_scored"], sc["precision_statement"]))
    d = sim["current_classifier"]["all_1440_worlds"]
    f = safety["official_labels_out_of_fold"]
    return {
        "classification": round(val["classification_score"], 3),
        "serious_caught": {"caught": sev["caught_as_high_or_critical"], "of": sev["true_high_or_critical"],
                           "critical_caught": sev["caught_as_critical"], "critical_of": sev["true_critical"]},
        "precision_statement": precision_statement(), "escalation_rule": escalation_rule(),
        "methods": [{"test": name, "records": int(n), "marked": p["escalated_records"],
                     "truly": round(100 * p["escalated_truly_actionable"], 1),
                     "serious_marked": p["escalated_high_or_critical"],
                     "serious_truly": round(100 * p["escalated_high_or_critical_truly_actionable"], 1),
                     "recall": round(100 * p["recall_of_true_high_or_critical"], 1)} for name, n, p in rows],
        "flag_precision": None if not sc else {"value": round(sc["flag_precision"], 2), "flags": sc["n_flags_valid"]},
        "languages": [{"language": x["name"], "records": x["n"], "score": round(x["classification_score"], 3),
                       "low": round(x["ci95"][0], 3), "high": round(x["ci95"][1], 3), "issue_correct": round(100 * x["issue_accuracy"], 1),
                       "serious_caught": x["high_or_critical_caught"], "serious_of": x["high_or_critical"]} for x in val["language"].values()],
        "primary_oof": round(oof["primary_score"], 3), "primary_in_sample": round(sc["primary_score"], 3) if sc else None,
        "classification_oof": round(oof["classification_score"], 3), "lead_score": round(oof["lead_score"], 3),
        "folds": [{"name": k, "score": round(v, 3)} for k, v in {**val["folds"], "average": val["fold_mean"]}.items()],
        "simulation": {"worlds": d["worlds"], "coverage": round(100 * d["detection_coverage"]), "lead": round(d["lead_score"], 3),
                       "false_per_week": round(d["false_alerts_per_week_without_incidents"], 1),
                       "by_format": [{"format": k, "coverage": round(100 * v)} for k, v in d["coverage_by_store_format"].items()]},
        "safety": {"found": f["rows_found"], "serious": f["truly_high_or_critical"]},
    }


@router.get("/lab/commands")
def commands() -> dict:
    src = dd.active_source_dir()
    weeks = (pd.read_csv(src / "week_calendar.csv")["week_start"].astype(str).str[:10].tolist()
             if (src / "week_calendar.csv").is_file() else [])
    weeks.sort()
    last = weeks[-1] if weeks else "YYYY-MM-DD"
    loop = official_command(src / "feedback.csv", "$w", "flags/$w.csv")
    return {"one_week": official_command(src / "feedback.csv", last, "week.csv"),
            "all_weeks": f"for w in {' '.join(weeks[-13:])}; do {loop}; done",
            "evaluator": ("python FULL_CODE/evaluate.py --submission submission/R5_predictions.csv "
                          "--truth data/feedback_labels_train.csv --flags submission/R5_emerging_flags.csv "
                          "--feedback data/feedback.csv --stores data/store_master.csv "
                          "--incidents data/emerging_incidents_train.csv --out FULL_CODE/artifacts/score.json")
                         if (dd.active_artifacts_dir() / "score.json").is_file() else None}


PRIORITY_FORMULA = ("100 * max_severity + 10 * ((mean_severity_rank - 1) / 3) + 15 * actionable_frac + min(15, 5 * ln(1 + complaints)) "
                    "+ min(15, rate_pct) + min(10, max(0, trend_pp)) + min(10, 2 * affected_stores) + (10 if emerging_alerts > 0 else 0) "
                    "+ min(10, 2.5 * evidence_count)")
HOW_IT_WORKS = [
    {"title": "The model", "text": "TF-IDF word (1–2 gram) and character (2–5 gram) features with metadata, linear SVMs and fixed company rules. "
                                   "It runs fully offline on a normal computer."},
    {"title": "Why this model", "text": "Embedding hybrids added very little (+0.004 on the official labels) and took far more computer time."},
    {"title": "Where the scores come from", "text": "The Scores and precision view. Its source files are in FULL_CODE/docs/evidence/."},
    {"title": "Known limits", "text": "Language tags (en, hi, ta, mr) are estimates. A misspelled store name never supports an official warning. "
                                      "Feedback is unverified: one post does not prove a wider problem, but every actionable high or critical "
                                      "complaint is escalated on its own."},
    {"title": "How problems are ordered", "text": "Problems are ordered by a management priority, capped at <95 points above 100 * max_severity "
                                                  "so a more serious band always comes first. It only orders the dashboard and never changes "
                                                  "H_final ranking or the competition submission."},
    {"title": "Corrections", "text": "Corrections are saved separately on this computer (local_state/workflow.db, or one file per dataset). "
                                     "They never change submission/R5_predictions.csv, artifacts/feedback_enriched.csv or the training data."},
]


@router.get("/lab/method")
def method() -> dict:
    ds = dd.active_dataset()
    art = dd.active_artifacts_dir()
    meta = json.loads((art / "dataset_meta.json").read_text(encoding="utf-8")) if (art / "dataset_meta.json").is_file() else {}
    audit = json.loads((art / "build_audit.json").read_text(encoding="utf-8")) if (art / "build_audit.json").is_file() else {}
    db = dd.active_db_path()
    rows = meta.get("rows", audit.get("rows"))
    build_s = meta.get("build_seconds", ds.get("build_seconds")) or audit.get("build_seconds")
    files = {n: json.loads((art / n).read_text(encoding="utf-8")) for n in ("dataset_meta.json", "build_audit.json", "verification.json", "score.json")
             if (art / n).is_file()}
    return {
        "dataset": {"name": meta.get("dataset_name") or ds["dataset_name"], "key": meta.get("dataset_key") or ds["dataset_key"],
                    "rows": rows, "hash": meta.get("dataset_hash") or ds.get("dataset_hash") or "Built-in",
                    "build_seconds": build_s, "source": meta.get("source_dir") or ds["source_dir"], "artifacts": str(art)},
        "how": HOW_IT_WORKS, "priority_formula": PRIORITY_FORMULA,
        "corrections": int(workflow_summary(db_path=db)["human_corrections"]),
        "correction_rows": dd.records(get_human_corrections(db_path=db)),
        "audit": dd.records(get_audit_log(limit=50, db_path=db)),
        "files": json.loads(json.dumps(files, default=str)),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Ghost Manager: a background look into each warning
# ----------------------------------------------------------------------------------------------------------------------
_ghost: dict[str, object] = {}
_ghost_ids: dict[tuple, str] = {}


def _job_json(job_id: str, job, demo: bool = False) -> dict:
    report = job.report
    return {"id": job_id, "title": job.title, "demo": demo, "pending": not (job.report or job.error),
            "current": job.current, "activity": [{"label": a, "finding": b} for a, b in job.activity],
            "error": job.error or None, "saved": job.saved, "demo_count": job.demo_count, "detected": job.detected,
            "preview": {"id": job.preview[0], "text": job.preview[1]} if job.preview else None,
            "report": json.loads(json.dumps(report, default=str)) if report else None,
            "tools": TOOLS, "can_retry": bool(report and report.get("mode") == "Offline" and configured_key())}


@router.get("/ghost")
def ghost(week: str | None = None, region: str | None = None, key: str | None = None) -> dict:
    """Start (or find) the investigation of each warning this week, or of one past warning by key."""
    v = view(week, region)
    rows = v.ff
    if key:
        as_of, store_id, issue_id = (key.split("|") + ["", "", ""])[:3]
        rows = v.alerts[v.alerts["as_of_week_start"].eq(as_of) & v.alerts["store_id"].eq(store_id) & v.alerts["issue_type_id"].eq(issue_id)]
    revision = dd.cache_token(v.art)
    out = []
    for alert in rows.to_dict("records"):
        identity = (revision, alert["as_of_week_start"], alert["store_id"], alert["issue_type_id"], bool(configured_key()))
        job_id = _ghost_ids.get(identity)
        job_obj = _ghost.get(job_id) if job_id else None
        if job_obj is None or getattr(job_obj, "error", ""):
            job_obj = schedule(v.m, alert, revision, dd.active_db_path())
            job_id = hashlib.sha1(repr(identity).encode()).hexdigest()[:12]
            _ghost[job_id], _ghost_ids[identity] = job_obj, job_id
        out.append({**_job_json(job_id, job_obj), "warning_key": f"{alert['as_of_week_start']}|{alert['store_id']}|{alert['issue_type_id']}"})
    return {"jobs": out, "gemini": bool(configured_key())}


@router.get("/ghost/job/{job_id}")
def ghost_job(job_id: str) -> dict:
    job_obj = _ghost.get(job_id)
    if job_obj is None:
        raise HTTPException(404, "No such investigation.")
    return _job_json(job_id, job_obj, demo=job_id.startswith("demo-"))


@router.post("/ghost/job/{job_id}/retry")
def ghost_retry(job_id: str, week: str | None = None, region: str | None = None) -> dict:
    job_obj = _ghost.get(job_id)
    if job_obj is None or not job_obj.report:
        raise HTTPException(404, "No finished investigation to retry.")
    v = view(week, region)
    r = job_obj.report
    hit = v.alerts[v.alerts["store_id"].eq(r["store_id"]) & v.alerts["issue_type_id"].eq(r["issue_id"]) & v.alerts["as_of_week_start"].eq(r["week"])]
    if hit.empty:
        raise HTTPException(404, "The warning is no longer in this dataset.")
    _ghost[job_id] = schedule(v.m, hit.iloc[0].to_dict(), dd.cache_token(v.art), dd.active_db_path(), refresh=True)
    return _job_json(job_id, _ghost[job_id])


@router.get("/ghost/job/{job_id}/download")
def ghost_download(job_id: str, kind: Literal["html", "json"] = "html") -> Response:
    job_obj = _ghost.get(job_id)
    if job_obj is None or not job_obj.report:
        raise HTTPException(404, "No finished investigation.")
    r = job_obj.report
    name = f"{'simulation' if job_id.startswith('demo-') else 'investigation'}_{r['week']}_{r['store_id']}_{r['issue_id']}"
    if kind == "json":
        return Response(json.dumps(r, ensure_ascii=False, indent=2, default=str), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{name}.json"'})
    return HTMLResponse(download_html(r), headers={"Content-Disposition": f'attachment; filename="{name}.html"'})


@router.get("/ghost/demo")
def ghost_demo_info() -> dict:
    return {"dataset": dd.active_dataset()["dataset_name"], "gemini": bool(configured_key())}


@router.post("/ghost/demo")
def ghost_demo_start() -> dict:
    job_id = f"demo-{uuid.uuid4().hex[:8]}"
    _ghost[job_id] = start_demo(_source())
    return _job_json(job_id, _ghost[job_id], demo=True)


@router.delete("/ghost/demo/{job_id}")
def ghost_demo_stop(job_id: str) -> dict:
    job_obj = _ghost.pop(job_id, None)
    if job_obj is not None:
        job_obj.cancelled = True
    return {"ok": True}
