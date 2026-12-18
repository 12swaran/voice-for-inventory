"""Weekly detector engine (Phase 13 order of operations), used by FULL_CODE/detect.py.

 1. Sunday cutoff of the requested week          4. classify (committed TF-IDF model; retrain from labels if unloadable)
 2. read feedback, keep created_at < next Monday  5. resolve stores, enrich, aggregate weeks <= requested week
 3. load reference files from the --feedback dir  6. score candidates (history strictly before each week)
                                                  7. select flags (walk forward week by week) + cite evidence
Only the requested week's flags are returned. Earlier weeks are re-derived from the same truncated data purely to
know which (store, issue) pairs were already flagged (repeat suppression); that state can only come from the past.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

from .config import FINAL_CONFIG, MAX_EVIDENCE_IDS
from .cube import build_cube
from .data import calendar_start, enrich, load_refs, monday_of
from .registry import run_config
from .select import FLAG_COLS, cite_evidence
from timestamps import local_time

FULL_CODE = Path(__file__).resolve().parents[1]
MODEL = FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib"


def load_classifier(data_dir: Path, model_path: Path = MODEL):
    if str(FULL_CODE) not in sys.path:
        sys.path.insert(0, str(FULL_CODE))
    from vos_classifier.pipeline import ClassifierPipeline
    if model_path.exists():
        try:
            return ClassifierPipeline.load(model_path), "committed_model"
        except Exception as e:  # e.g. incompatible scikit-learn -> retrain from the official labels (allowed by the rules)
            print(f"could not load {model_path.name} ({type(e).__name__}); retraining from feedback_labels_train.csv", file=sys.stderr)
    return ClassifierPipeline.train(data_dir), "retrained_from_labels"


def detect_from_predictions(fb: pd.DataFrame, pred: pd.DataFrame, refs: dict, monday: pd.Timestamp, config: dict = FINAL_CONFIG,
                            timings: dict | None = None) -> pd.DataFrame:
    """Everything after classification. fb/pred must already be truncated at the week's Sunday."""
    timings = {} if timings is None else timings
    t = time.perf_counter()
    m = enrich(fb, pred, refs)
    timings["enrich_s"] = time.perf_counter() - t
    w_target = int((monday - calendar_start(refs)).days // 7)
    if w_target < 0:
        return pd.DataFrame(columns=FLAG_COLS)
    t = time.perf_counter()
    cube = build_cube(m, refs, n_weeks=w_target + 1, count_mode=config.get("count_mode", "all"))
    timings["aggregate_s"] = time.perf_counter() - t
    t = time.perf_counter()
    sel, _ = run_config(cube, config)
    sel = sel[sel["w"] == w_target]
    timings["detect_s"] = time.perf_counter() - t
    t = time.perf_counter()
    flags = cite_evidence(cube, sel, max_ids=MAX_EVIDENCE_IDS)
    timings["evidence_s"] = time.perf_counter() - t
    return flags


def run_week(feedback_path: str | Path, asof: str, config: dict = FINAL_CONFIG, model_path: Path = MODEL) -> tuple[pd.DataFrame, dict]:
    timings = {}
    t0 = time.perf_counter()
    feedback_path = Path(feedback_path)
    data_dir = feedback_path.resolve().parent
    refs = load_refs(data_dir)
    monday = monday_of(asof)
    cutoff = monday + pd.Timedelta(days=7)                   # strictly before next Monday 00:00 = Sunday 23:59:59
    t = time.perf_counter()
    fb = pd.read_csv(feedback_path, dtype={"store_id": str})
    fb = fb[local_time(fb["created_at"]) < cutoff].reset_index(drop=True)
    timings["read_s"] = time.perf_counter() - t
    if fb.empty:                                             # nothing was received by that Sunday, so nothing can be flagged
        return pd.DataFrame(columns=FLAG_COLS), {"monday": monday.strftime("%Y-%m-%d"), "rows_used": 0, "classifier": "not_needed",
                                                 "classify_s": 0.0, "total_s": round(time.perf_counter() - t0, 3)}
    t = time.perf_counter()
    pipe, how = load_classifier(data_dir, model_path)
    timings["model_load_s"] = time.perf_counter() - t
    t = time.perf_counter()
    pred = pipe.classify(fb, data_dir)
    timings["classify_s"] = time.perf_counter() - t
    flags = detect_from_predictions(fb, pred, refs, monday, config, timings)
    timings["total_s"] = time.perf_counter() - t0
    info = {"monday": monday.strftime("%Y-%m-%d"), "rows_used": len(fb), "classifier": how, **{k: round(v, 3) for k, v in timings.items()}}
    return flags, info
