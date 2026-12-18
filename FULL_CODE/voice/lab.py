"""Controlled backend operations for the Data workspace and the Evaluation lab (no Streamlit here).

`run_detector` starts the official detect.py as a separate process with a fixed argument list: no shell, and the only
user-supplied values are an existing dataset folder and a validated date.
"""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from timestamps import local_time
from vos_classifier import load_engine
from vos_classifier.policy import NO_STORE_NEEDED, validate_taxonomy

from .actions import get_action_details
from .explain import explain_prediction

ROOT = Path(__file__).resolve().parents[2]
DETECT = ROOT / "FULL_CODE" / "detect.py"
TIME_LIMIT_S = 600          # official limit per weekly run
MAX_UPLOAD_ROWS = 50_000
CHANNELS = ("online_review", "in_app", "staff_shift_note", "call_centre_ticket")


def run_detector(data_dir: str | Path, as_of: Any) -> dict[str, Any]:
    """Run the official weekly command on `data_dir` and return command, status, runtime, log and flags."""
    feedback = Path(data_dir).resolve() / "feedback.csv"
    if not feedback.is_file():
        raise FileNotFoundError(f"feedback.csv was not found in {feedback.parent}")
    day = pd.Timestamp(as_of).strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory(prefix="vos_detect_") as tmp:
        out = Path(tmp) / "flags.csv"
        cmd = [sys.executable, str(DETECT), "--feedback", str(feedback), "--as-of", day, "--out", str(out)]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=TIME_LIMIT_S, check=False)
            code, log = proc.returncode, (proc.stdout + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            code, log = -1, f"Stopped: the run passed the official limit of {TIME_LIMIT_S} seconds."
        except OSError as exc:
            code, log = -1, str(exc)
        seconds = time.perf_counter() - t0
        csv_text, flags = "", pd.DataFrame()
        if code == 0:
            try:
                csv_text = out.read_text(encoding="utf-8")
                flags = pd.read_csv(io.StringIO(csv_text), dtype={"store_id": str})
                monday = pd.Timestamp(day) - pd.Timedelta(days=pd.Timestamp(day).weekday())
                if list(flags.columns) != FLAG_FIELDS or flags.isna().any().any():
                    raise ValueError("Missing fields or unexpected columns")
                if not flags.as_of_week_start.eq(monday.strftime("%Y-%m-%d")).all():
                    raise ValueError("The output covers a different week")
                if len(flags) > 3 or flags.duplicated(["store_id", "issue_type_id"]).any():
                    raise ValueError("Too many or duplicate alerts")
                for ids in flags.evidence_feedback_ids:
                    if len({fid.strip() for fid in str(ids).split(";") if fid.strip()}) < 2:
                        raise ValueError("Insufficient supporting feedback")
                if not pd.to_numeric(flags.confidence).between(0, 1).all():
                    raise ValueError("Invalid confidence")
            except (OSError, ValueError) as exc:
                code, log = -1, f"{log}\nCould not read detector results. {exc}"
                csv_text, flags = "", pd.DataFrame()
    return {"ok": code == 0, "command": official_command(feedback, day, "flags.csv"), "returncode": code,
            "seconds": round(seconds, 2), "log": log, "csv": csv_text, "flags": flags}


FLAG_FIELDS = ["as_of_week_start", "store_id", "issue_type_id", "confidence", "evidence_feedback_ids"]


def same_flags(saved: pd.DataFrame, live: pd.DataFrame) -> bool:
    """Compare the five official fields independently of CSV row order and inferred types."""
    def normalized(df):
        result = df[FLAG_FIELDS].astype(str)
        result["confidence"] = pd.to_numeric(df.confidence).astype(float)
        return result.sort_values(FLAG_FIELDS).reset_index(drop=True)
    return normalized(saved).equals(normalized(live))


def official_command(feedback: str | Path, as_of: str, out: str) -> str:
    """The copyable command line, run from the project folder (paths with spaces are quoted)."""
    path = Path(feedback)
    try:
        path = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        pass
    quoted = f'"{path}"' if " " in str(path) else str(path)
    return f"python FULL_CODE/detect.py --feedback {quoted} --as-of {as_of} --out {out}"


def classify_one(text: str, data_dir: str | Path, *, channel=None, store_id=None, rating=None) -> dict[str, Any]:
    """Classify one new complaint with the saved model and the active dataset's stores and taxonomy."""
    if not str(text).strip():
        raise ValueError("Type a complaint first.")
    table = classify_table(pd.DataFrame([{"text": text, "channel": channel, "store_id": store_id, "rating": rating}]), data_dir)
    row = table.iloc[0].to_dict()
    taxonomy = pd.read_csv(Path(data_dir) / "issue_taxonomy.csv")
    row["explanation"] = explain_prediction(load_engine(), str(text), row, taxonomy, channel, rating)
    return row


def classify_table(df: pd.DataFrame, data_dir: str | Path) -> pd.DataFrame:
    """Classify a table of new feedback. Only `text` is required; results are never added to any dataset."""
    df = df.rename(columns=lambda c: str(c).strip())
    if "text" not in df.columns:
        raise ValueError("The file needs a column named 'text'. Found: " + ", ".join(map(str, df.columns)))
    if df.empty:
        raise ValueError("The file has column names but no feedback rows.")
    if len(df) > MAX_UPLOAD_ROWS:
        raise ValueError(f"The file has {len(df):,} rows; the limit here is {MAX_UPLOAD_ROWS:,}. Load it as a full dataset instead.")
    keep = [c for c in ("feedback_id", "channel", "created_at", "store_id", "rating", "text") if c in df.columns]
    df = df[keep].copy()
    blank = df["text"].isna() | df["text"].astype(str).str.strip().eq("")
    if blank.any():
        raise ValueError(f"{int(blank.sum())} row(s) have no feedback text. First at data row {int(blank.to_numpy().argmax()) + 1}.")
    if "feedback_id" in df.columns and (df["feedback_id"].isna().any() or df["feedback_id"].duplicated().any()):
        raise ValueError("feedback_id must be filled in and unique. Remove the column to have ids created for you.")
    if "created_at" in df.columns and local_time(df["created_at"], errors="coerce").isna().ne(df["created_at"].isna()).any():
        raise ValueError("Some created_at values are not valid dates.")
    if "store_id" in df.columns:
        df["store_id"] = df["store_id"].astype(object).where(df["store_id"].notna(), None)
    d = Path(data_dir)
    validate_taxonomy(pd.read_csv(d / "issue_taxonomy.csv"), require_routing_cols=True)
    pred = load_engine().classify(df, d)
    stores = pd.read_csv(d / "store_master.csv", dtype={"store_id": str}).set_index("store_id")
    pred["store_name"] = pred["store_id_inferred"].map(stores["store_name"])
    pred["region"] = pred["store_id_inferred"].map(stores["region"])
    pred["recommended_action"] = [get_action_details(r.issue_type_id, r.owner_function, r.severity)["step"] for r in pred.itertuples()]
    pred["review_reason"] = [
        "; ".join(x for x in (
            "the two best categories are close" if r.needs_review and not r.safety_word else "",
            "mentions a safety or hygiene word but rated low" if r.safety_word else "",
            "store not identified" if r.store_source in ("unresolved", "ambiguous") and r.issue_type_id.startswith("IT")
            and r.issue_type_id not in NO_STORE_NEEDED else "",
            "store matched from a misspelling" if r.store_source == "text_fuzzy" else "",
            "serious complaint not written in English" if r.lang != "en" and r.severity in ("high", "critical") else "",
        ) if x) for r in pred.itertuples()]
    pred["review_required"] = pred["review_reason"].ne("")
    pred.insert(1, "text", df["text"].to_numpy())
    return pred


def read_feedback_csv(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise ValueError("The file is empty.")
    try:
        return pd.read_csv(io.BytesIO(raw), dtype={"store_id": str})
    except UnicodeDecodeError as exc:
        raise ValueError("The file is not UTF-8 text. Save it as 'CSV UTF-8' and try again.") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"The file could not be read as CSV: {exc}") from exc
