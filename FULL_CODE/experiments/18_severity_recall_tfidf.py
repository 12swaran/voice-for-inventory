"""Handover check follow-up: can the selected TF-IDF engine catch more high / critical complaints WITHOUT Hugging Face?

Finding that triggered this (17_handover_checks + de_results): the hybrid (TF-IDF + Indic-E5) has higher high-or-critical
recall than TF-IDF on all 4 official folds (about +3.6 pp on average). This script tries two cheap TF-IDF-only remedies:

* cw:    severity SVM with class_weight="balanced" (more weight on the rarer high/critical rows)
* delta: a bias added to the SVM decision scores of "high" and "critical" before argmax

Selection rule (fixed before running, nested so the outer validation weeks are never used for selection):
* For each outer fold, run GroupKFold(3) on that fold's TRAINING rows (groups = duplicate-text groups).
* Score every (cw, delta) on the inner folds.
* Keep candidates whose mean inner classification score is >= the current engine's (cw=None, delta=0) inner score - 0.002.
* Among them pick the highest mean inner high-or-critical recall. On ties pick the smaller delta, then cw=None.
* Evaluate the pick on the outer validation weeks.

Adoption rule: adopt only if, on the outer folds, the mean classification score drops by <= 0.002 AND high-or-critical recall
improves on at least 3 of the 4 folds. Independent AI-reference labels are NOT used.

Run: python FULL_CODE/experiments/18_severity_recall_tfidf.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, jdump, load_prepared, load_taxonomy, splits  # noqa: E402

from vos_classifier.metrics import summarize  # noqa: E402
from vos_classifier.model import VoSClassifier, scores  # noqa: E402
from vos_classifier.pipeline import FINAL_CONFIG  # noqa: E402
from vos_classifier.policy import apply_policy  # noqa: E402

CWS = (None, "balanced")
DELTAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
TOL = 0.002


def cfg_for(cw):
    c = json.loads(json.dumps(FINAL_CONFIG))
    c["severity"]["class_weight"] = cw
    return c


def predict_all_deltas(clf: VoSClassifier, df: pd.DataFrame) -> dict:
    """One model fit -> predictions for every delta (only the severity argmax changes; rules are re-applied)."""
    base = clf.predict(df)
    X = clf.fb.transform(df)
    cls, S = scores(clf.m_sev, X)
    cls = list(cls)
    out = {}
    for d in DELTAS:
        S2 = S.copy()
        for c in ("high", "critical"):
            if c in cls:
                S2[:, cls.index(c)] += d
        pre = pd.DataFrame({"issue_type_id": base.issue_type_id.values, "severity": np.array(cls)[S2.argmax(1)],
                            "actionable": base.actionable.values}, index=df.index)
        out[d] = apply_policy(pre, clf.taxonomy, df.store_known.to_numpy(), df.text, clf.config["policy"])
    return out


def metrics(truth, p):
    m = summarize(truth, p[["issue_type_id", "severity", "actionable"]])
    return {k: m[k] for k in ("classification_score", "severity_weighted_f1", "high_or_critical_recall", "critical_recall", "all_three_correct")}


def truth_of(df):
    return df[["issue_type_id", "severity", "actionable"]].astype({"actionable": int})


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    res = {"rule": __doc__.split("Selection rule")[1].strip()[:900], "folds": {}}
    for fold, (tr, va) in splits(df).items():
        # ---- inner selection on training weeks only
        inner = {}
        for a, b in GroupKFold(n_splits=3).split(tr, groups=tr.dup_group):
            ta, tb = tr.iloc[a], tr.iloc[b]
            for cw in CWS:
                clf = VoSClassifier(cfg_for(cw)).fit(ta, tax)
                for d, p in predict_all_deltas(clf, tb).items():
                    inner.setdefault((cw, d), []).append(metrics(truth_of(tb), p))
        inner_mean = {k: {m: float(np.mean([x[m] for x in v if x[m] is not None])) for m in v[0]} for k, v in inner.items()}
        ref = inner_mean[(None, 0.0)]["classification_score"]
        ok = [k for k, v in inner_mean.items() if v["classification_score"] >= ref - TOL]
        pick = sorted(ok, key=lambda k: (-round(inner_mean[k]["high_or_critical_recall"], 6), k[1], k[0] is not None))[0]
        # ---- outer evaluation: current engine vs pick (+ full grid for transparency)
        outer = {}
        for cw in CWS:
            clf = VoSClassifier(cfg_for(cw)).fit(tr, tax)
            for d, p in predict_all_deltas(clf, va).items():
                outer[f"{cw}|{d}"] = metrics(truth_of(va), p)
        res["folds"][fold] = {"inner_pick": {"class_weight": pick[0], "delta": pick[1]}, "inner_mean": {f"{k[0]}|{k[1]}": v for k, v in inner_mean.items()},
                              "outer_current": outer["None|0.0"], "outer_pick": outer[f"{pick[0]}|{pick[1]}"], "outer_grid": outer}
        c, p = outer["None|0.0"], outer[f"{pick[0]}|{pick[1]}"]
        print(f"{fold:18s} pick cw={pick[0]} delta={pick[1]} | current cls={c['classification_score']:.4f} hiRec={c['high_or_critical_recall']:.3f} "
              f"| pick cls={p['classification_score']:.4f} hiRec={p['high_or_critical_recall']:.3f} crit={p['critical_recall']}", flush=True)
    F = res["folds"]
    d_cls = float(np.mean([F[f]["outer_pick"]["classification_score"] - F[f]["outer_current"]["classification_score"] for f in F]))
    n_up = int(sum(F[f]["outer_pick"]["high_or_critical_recall"] > F[f]["outer_current"]["high_or_critical_recall"] + 1e-9 for f in F))
    res["summary"] = {"mean_delta_classification": round(d_cls, 4), "folds_with_higher_hi_recall": n_up,
                      "mean_hi_recall_current": round(float(np.mean([F[f]["outer_current"]["high_or_critical_recall"] for f in F])), 4),
                      "mean_hi_recall_pick": round(float(np.mean([F[f]["outer_pick"]["high_or_critical_recall"] for f in F])), 4),
                      "adopt": bool(d_cls >= -TOL and n_up >= 3)}
    picks = {(F[f]["inner_pick"]["class_weight"], F[f]["inner_pick"]["delta"]) for f in F}
    res["summary"]["picks_consistent"] = len(picks) == 1
    res["summary"]["picks"] = sorted(f"{a}|{b}" for a, b in picks)
    print(json.dumps(res["summary"], indent=1))
    jdump(res, RESULTS / "severity_recall_tfidf.json")


if __name__ == "__main__":
    main()
