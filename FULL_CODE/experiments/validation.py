"""Shared helpers for the validation scripts that run from this repository alone (they need only data/).

Protocol, the same as the original model selection: train on weeks 1-10, score weeks 11-13, plus three expanding-window
folds (1-7 -> 8-9, 1-9 -> 10-11, 1-11 -> 12-13). Scores use the official formulas (vos_classifier/metrics.py).
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FULL_CODE = Path(__file__).resolve().parents[1]
ROOT = FULL_CODE.parent
DATA = ROOT / "data"
EVIDENCE = FULL_CODE / "docs" / "evidence"
sys.path.insert(0, str(FULL_CODE))

from vos_classifier.features import norm_for_dedup  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402
from vos_classifier.pipeline import FINAL_CONFIG, ClassifierPipeline, _read_assets  # noqa: E402

LABELS = ["issue_type_id", "severity", "actionable"]
LANGS = {"en": "English", "hi": "Hinglish", "ta": "Tamil", "mr": "Marathi"}
FOLDS = {"main: weeks 1-10 -> 11-13": (10, 11, 13), "weeks 1-7 -> 8-9": (7, 8, 9), "weeks 1-9 -> 10-11": (9, 10, 11),
         "weeks 1-11 -> 12-13": (11, 12, 13)}


def labelled_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labelled rows with the same preprocessing as training, and the taxonomy."""
    fb = pd.read_csv(DATA / "feedback.csv", dtype={"store_id": str})
    lab = pd.read_csv(DATA / "feedback_labels_train.csv")
    assets = _read_assets(DATA)
    df = ClassifierPipeline._prepare(fb.merge(lab, on="feedback_id", how="inner", validate="1:1"), assets)
    df["actionable"] = df["actionable"].astype(int)
    df["group"] = df["text"].map(norm_for_dedup)
    return df, assets["taxonomy"]


def config_with(text: dict | None = None) -> dict:
    cfg = copy.deepcopy(FINAL_CONFIG)
    cfg["features"].pop("text", None)
    if text:
        cfg["features"]["text"] = text
    return cfg


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, tax: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return VoSClassifier(copy.deepcopy(cfg)).fit(train, tax).predict(test)


def chronological(df: pd.DataFrame, tax: pd.DataFrame, cfg: dict, after=None) -> dict:
    """Scores for every fold and, for the main fold, per language. `after(pred, rows)` may change the predictions."""
    out: dict = {"folds": {}}
    for name, (last_train, first, last) in FOLDS.items():
        tr, va = df[df.week <= last_train], df[df.week.between(first, last)]
        p = fit_predict(tr, va, tax, cfg)
        if after is not None:
            p = after(p, va)
        s = summarize(va[LABELS], p[LABELS])
        out["folds"][name] = round(s["classification_score"], 4)
        if name.startswith("main"):
            out["main"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()
                           if k in ("n", "classification_score", "issue_macro_f1", "severity_weighted_f1", "actionable_f1",
                                    "high_or_critical_recall", "critical_recall", "actionable_precision")}
            out["language"] = {lg: {"n": int((va.lang == lg).sum()),
                                    "classification_score": round(summarize(va.loc[va.lang == lg, LABELS], p.loc[va.lang == lg, LABELS])["classification_score"], 4)}
                               for lg in LANGS}
    out["fold_mean"] = round(float(np.mean(list(out["folds"].values()))), 4)
    return out


def gate(new: dict, base: dict) -> dict:
    """Non-inferiority rule fixed before the runs: every line must hold."""
    checks = {
        "classification >= baseline (weeks 11-13)": new["main"]["classification_score"] >= base["main"]["classification_score"] - 1e-9,
        "four-fold mean >= baseline": new["fold_mean"] >= base["fold_mean"],
        "no language drops by more than 0.01": all(new["language"][lg]["classification_score"] >= base["language"][lg]["classification_score"] - 0.01 for lg in LANGS),
        "high/critical recall >= baseline": new["main"]["high_or_critical_recall"] >= base["main"]["high_or_critical_recall"] - 1e-9,
    }
    return {"checks": {k: bool(v) for k, v in checks.items()}, "passed": all(checks.values())}


def official_evaluator(pred: pd.DataFrame, truth: Path, out: Path, flags: Path | None = None) -> dict:
    """Run the unmodified evaluate.py on a predictions table."""
    pred_path = out.with_suffix(".predictions.tmp.csv")
    pred[["feedback_id", *LABELS]].to_csv(pred_path, index=False)
    cmd = [sys.executable, str(FULL_CODE / "evaluate.py"), "--submission", str(pred_path), "--truth", str(truth), "--feedback",
           str(DATA / "feedback.csv"), "--stores", str(DATA / "store_master.csv"), "--incidents", str(DATA / "emerging_incidents_train.csv"), "--out", str(out)]
    if flags is not None:
        cmd += ["--flags", str(flags)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
    finally:
        pred_path.unlink(missing_ok=True)
    return json.loads(out.read_text(encoding="utf-8"))


def save(name: str, obj) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", EVIDENCE / name)


def out_of_fold(df: pd.DataFrame, tax: pd.DataFrame, cfg: dict, n_splits: int = 5) -> pd.DataFrame:
    """One prediction per labelled row from a model that never saw that row or any row with the same (normalised) text."""
    from sklearn.model_selection import GroupKFold
    parts = [fit_predict(df.iloc[a], df.iloc[b], tax, cfg) for a, b in GroupKFold(n_splits).split(df, groups=df["group"])]
    return pd.concat(parts).loc[df.index]
