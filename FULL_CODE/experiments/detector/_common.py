"""Shared paths/helpers for the emerging-issue experiments (development only; never used by FULL_CODE/detect.py)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FULL_CODE = HERE.parents[1]
ROOT = FULL_CODE.parent
DATA = ROOT / "data"
PACK = FULL_CODE                    # the official evaluate.py is committed here
OUT = Path(os.environ.get("VOS_EXPERIMENTS_DIR") or FULL_CODE / "local_state" / "experiments")   # not packaged
RESULTS = OUT / "results" / "detector"
WORK = OUT / "work" / "detector"
RESULTS.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(FULL_CODE))

from emerging.cube import build_cube  # noqa: E402
from emerging.data import enrich, load_refs  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def classify_cached(data_dir: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiments classify the full file once (the classifier is row-independent: test_leakage.py proves that a row's
    prediction does not depend on which other rows are present). Cache is keyed by the feedback file's hash."""
    from vos_classifier.pipeline import ClassifierPipeline
    fb = pd.read_csv(data_dir / "feedback.csv", dtype={"store_id": str})
    key = sha(data_dir / "feedback.csv") + "_" + sha(FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib")
    cache = WORK / f"pred_{key}.pkl"          # our own locally written cache (trusted), never shipped
    if cache.exists():
        pred = pd.read_pickle(cache)
    else:
        pipe = ClassifierPipeline.load(FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib")
        pred = pipe.classify(fb, data_dir)
        pred.to_pickle(cache)
    return fb, pred


def master_and_cube(data_dir: Path = DATA, count_mode: str = "all"):
    refs = load_refs(data_dir)
    fb, pred = classify_cached(data_dir)
    m = enrich(fb, pred, refs)
    W = int(m["week_index"].max())
    return refs, fb, pred, m, build_cube(m, refs, W, count_mode=count_mode)


def dump(obj, name: str):
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)), encoding="utf-8")
    return p


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
