"""Shared experiment utilities: data loading, splits, embedding lookup, evaluation slices, baseline wrapper."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FULL_CODE"))
from vos_classifier.metrics import summarize  # noqa: E402

OUT = Path(os.environ.get("VOS_EXPERIMENTS_DIR") or ROOT / "FULL_CODE" / "local_state" / "experiments")   # not packaged
WORK = OUT / "work"
DATA = ROOT / "data"
RESULTS = OUT / "results"
for _d in (WORK, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)
RARE_MAX_TRAIN = 50       # categories with <= 50 labelled examples in weeks 1-10 are reported as "rare"


def load_prepared() -> pd.DataFrame:
    return pd.read_pickle(WORK / "prepared.pkl")


def load_taxonomy() -> pd.DataFrame:
    return pd.read_csv(DATA / "issue_taxonomy.csv")


class EmbStore:
    """Lookup of cached experiment embeddings by feedback_id (experiments only; production re-embeds)."""

    def __init__(self, tag: str):
        self.tag = tag
        self.map = {}
        for rows in ("all", "labelled"):
            p = WORK / f"emb_{tag}_{rows}.npy"
            if p.exists():
                X = np.load(p)
                ids = pd.read_csv(WORK / f"emb_{tag}_{rows}_ids.csv").feedback_id.tolist()
                self.X = X
                self.map = dict(zip(ids, range(len(ids))))
                break
        if not self.map:
            raise FileNotFoundError(f"no cached embeddings for {tag}")

    def get(self, ids) -> np.ndarray:
        return self.X[[self.map[i] for i in ids]]


def splits(df: pd.DataFrame) -> dict:
    L = df[df.labelled]
    out = {"main": (L[L.week <= 10], L[(L.week >= 11) & (L.week <= 13)])}
    # expanding-window rolling chronological folds
    for tr_end, va in ((7, (8, 9)), (9, (10, 11)), (11, (12, 13))):
        out[f"roll_w1-{tr_end}_w{va[0]}-{va[1]}"] = (L[L.week <= tr_end], L[(L.week >= va[0]) & (L.week <= va[1])])
    return out


def eval_slices(val: pd.DataFrame, pred: pd.DataFrame, train: pd.DataFrame) -> dict:
    truth = val[["issue_type_id", "severity", "actionable"]].astype({"actionable": int})
    p = pred.loc[val.index, ["issue_type_id", "severity", "actionable"]]
    res = {"all": summarize(truth, p)}
    seen = set(train.norm)
    dedup = ~val.norm.isin(seen)
    res["dedup"] = summarize(truth[dedup], p[dedup])
    for lang in ("en", "hi", "ta", "mr"):
        m = (val.lang == lang).to_numpy()
        res[f"lang_{lang}"] = summarize(truth[m], p[m])
    for ch in ("online_review", "in_app", "staff_shift_note", "call_centre_ticket"):
        m = (val.channel == ch).to_numpy()
        res[f"ch_{ch}"] = summarize(truth[m], p[m])
    counts = train.issue_type_id.value_counts()
    rare = set(counts[counts <= RARE_MAX_TRAIN].index)
    m = val.issue_type_id.isin(rare).to_numpy()
    sub_t, sub_p = truth[m], p[m]
    rare_f1 = {}
    for c in sorted(rare):
        tp = int(((sub_t.issue_type_id == c) & (sub_p.issue_type_id == c)).sum())
        fp = int(((truth.issue_type_id != c) & (p.issue_type_id == c)).sum())
        fn = int(((sub_t.issue_type_id == c) & (sub_p.issue_type_id != c)).sum())
        rare_f1[c] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    res["rare_classes"] = {"classes": sorted(rare), "mean_f1": float(np.mean(list(rare_f1.values()))) if rare_f1 else None,
                           "per_class_f1": rare_f1, "n_val_rows": int(m.sum())}
    return res


# ------------------------------------------------------------------------------------------------ organisers' baseline
def baseline_predict(df: pd.DataFrame, tax: pd.DataFrame) -> pd.DataFrame:
    import importlib.util
    spec = importlib.util.spec_from_file_location("baseline", ROOT / "pack" / "baseline" / "baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.label(df[["feedback_id", "text"]].copy(), tax.set_index("issue_type_id"))
    return out[["issue_type_id", "severity", "actionable"]].set_index(df.index)


def jdump(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    path.write_text(json.dumps(obj, indent=2, default=conv, ensure_ascii=False), encoding="utf-8")


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
