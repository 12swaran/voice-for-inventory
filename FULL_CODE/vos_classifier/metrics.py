"""Metrics identical to the official evaluate.py (functions re-implemented 1:1 and cross-checked in tests),
plus the diagnostic metrics requested (per-class P/R/F1, confusion matrices, dangerous under-estimation ...)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

SEVERITIES = ["low", "medium", "high", "critical"]
ISSUE_TYPES = [f"IT{i:02d}" for i in range(1, 31)] + ["NI01", "NI02", "NI03"]


# ---- official formulas (copied from evaluate.py) ---------------------------------------------------------
def f1_per_class(y_true, y_pred, labels) -> dict:
    out = {}
    for c in labels:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        out[c] = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return out


def macro_f1(y_true, y_pred) -> float:
    labels = sorted(set(np.asarray(y_true).tolist()))
    f = f1_per_class(np.asarray(y_true), np.asarray(y_pred), labels)
    return float(np.mean([f[c] for c in labels]))


def weighted_f1(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = sorted(set(y_true.tolist()))
    f = f1_per_class(y_true, y_pred, labels)
    w = np.array([np.sum(y_true == c) for c in labels], float)
    return float(np.sum(w * np.array([f[c] for c in labels])) / w.sum())


def binary_f1(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def classification_score(issue_f1, sev_f1, act_f1) -> float:
    return 0.5 * issue_f1 + 0.25 * sev_f1 + 0.25 * act_f1


# ---- summary ---------------------------------------------------------------------------------------------
def summarize(truth: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """truth / pred: aligned DataFrames with issue_type_id, severity, actionable."""
    ti, pi = truth.issue_type_id.to_numpy(), pred.issue_type_id.to_numpy()
    ts, ps = truth.severity.to_numpy(), pred.severity.to_numpy()
    ta, pa = truth.actionable.astype(int).to_numpy(), pred.actionable.astype(int).to_numpy()
    n = len(ti)
    if n == 0:
        return {"n": 0}
    i_f1, s_f1, a_f1 = macro_f1(ti, pi), weighted_f1(ts, ps), binary_f1(ta, pa)
    rank = {s: k for k, s in enumerate(SEVERITIES)}
    tr, pr = np.vectorize(rank.get)(ts), np.vectorize(rank.get)(ps)
    hi = tr >= 2
    crit = tr == 3
    tp = int(((ta == 1) & (pa == 1)).sum()); fp = int(((ta == 0) & (pa == 1)).sum())
    fn = int(((ta == 1) & (pa == 0)).sum()); tn = int(((ta == 0) & (pa == 0)).sum())
    return dict(
        n=n,
        issue_accuracy=float((ti == pi).mean()), issue_macro_f1=i_f1,
        severity_accuracy=float((ts == ps).mean()), severity_weighted_f1=s_f1,
        actionable_accuracy=float((ta == pa).mean()), actionable_f1=a_f1,
        classification_score=classification_score(i_f1, s_f1, a_f1),
        all_three_correct=float(((ti == pi) & (ts == ps) & (ta == pa)).mean()),
        high_or_critical_recall=float((pr[hi] >= 2).mean()) if hi.any() else None,
        critical_recall=float((pr[crit] == 3).mean()) if crit.any() else None,
        dangerous_underestimated=int((hi & (pr < tr)).sum()),
        dangerous_underestimated_rate=float((pr[hi] < tr[hi]).mean()) if hi.any() else None,
        severity_underestimated_any=float((pr < tr).mean()), severity_overestimated_any=float((pr > tr).mean()),
        actionable_precision=tp / (tp + fp) if tp + fp else 0.0, actionable_recall=tp / (tp + fn) if tp + fn else 0.0,
        actionable_fpr=fp / (fp + tn) if fp + tn else 0.0, actionable_fnr=fn / (fn + tp) if fn + tp else 0.0,
    )


def per_class_table(y_true, y_pred, labels) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"label": labels, "precision": p, "recall": r, "f1": f, "support": s})


def confusion(y_true, y_pred, labels) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
