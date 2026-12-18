"""Experiments A (TF-IDF), B (frozen Indic-E5 embeddings) and C (hybrid) - pure ML, no business rules.

* Separate classifier per target (issue / severity / actionable), "direct" strategy.
* Hyper-parameters (C, embedding weight) are chosen by 3-fold GroupKFold inner CV on the TRAINING weeks only
  (groups = normalised-text duplicate groups, so near-identical texts never straddle inner folds).
  The week 11-13 validation split is used once per configuration for reporting.
* Vectorisers / scalers are fitted on training rows only (inside every inner fold as well).

Run: python FULL_CODE/experiments/04_experiments_abc.py
Outputs: results/abc_results.json, results/val_predictions/<exp>.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS,
    EmbStore,
    Timer,
    baseline_predict,
    eval_slices,
    jdump,
    load_prepared,
    load_taxonomy,
    splits,
)

from vos_classifier.metrics import binary_f1, macro_f1, weighted_f1  # noqa: E402
from vos_classifier.model import FeatureBuilder, make_estimator, scores  # noqa: E402

TARGETS = {"issue": ("issue_type_id", macro_f1), "severity": ("severity", weighted_f1), "actionable": ("actionable", binary_f1)}
GRID = {"svm": [0.1, 0.3, 1.0, 3.0], "lr": [10.0, 100.0], "rbf": [1.0, 3.0, 10.0]}
EMB_TAG = "onnx-int8_query"
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

FEATURE_SETS = {
    "A_word": dict(word=True, char=False, emb=False, meta=False),
    "A_char": dict(word=False, char=True, emb=False, meta=False),
    "A_word+char": dict(word=True, char=True, emb=False, meta=False),
    "A_word+char+meta": dict(word=True, char=True, emb=False, meta=True, w_meta=0.5),
    "B_e5": dict(word=False, char=False, emb=True, meta=False),
    "B_e5+meta": dict(word=False, char=False, emb=True, meta=True, w_meta=0.5),
    "C_hybrid": dict(word=True, char=True, emb=True, meta=True, w_meta=0.5, w_emb=1.0),
}
MODELS = {"A": ["svm", "lr"], "B": ["svm", "lr", "rbf"], "C": ["svm", "lr"]}


def yv(df, col):
    return df[col].astype(int).to_numpy() if col == "actionable" else df[col].to_numpy()


def inner_cv_select(fs: dict, model: str, tr: pd.DataFrame, emb_tr, w_emb_grid=(None,)) -> dict:
    """Return best C (and w_emb) per target using GroupKFold(3) on training rows."""
    gkf = GroupKFold(n_splits=3)
    folds = list(gkf.split(tr, groups=tr.dup_group))
    best = {}
    for w_emb in w_emb_grid:
        f = dict(fs, **({"w_emb": w_emb} if w_emb is not None else {}))
        cache = []
        for a, b in folds:
            fb = FeatureBuilder(f).fit(tr.iloc[a])
            Xa = fb.transform(tr.iloc[a], None if emb_tr is None else emb_tr[a])
            Xb = fb.transform(tr.iloc[b], None if emb_tr is None else emb_tr[b])
            cache.append((Xa, Xb, a, b))
        for t, (col, metric) in TARGETS.items():
            for C in GRID[model]:
                vals = []
                for Xa, Xb, a, b in cache:
                    est = make_estimator({"model": model, "C": C, "class_weight": "balanced" if t == "issue" else None})
                    est.fit(Xa, yv(tr.iloc[a], col))
                    vals.append(metric(yv(tr.iloc[b], col), est.predict(Xb)))
                m = float(np.mean(vals))
                if t not in best or m > best[t]["cv"]:
                    best[t] = {"C": C, "w_emb": w_emb, "cv": m}
    return best


def fit_predict(fs: dict, model: str, params: dict, tr, va, emb_tr, emb_va, return_scores=False):
    out = pd.DataFrame(index=va.index)
    sc = {}
    t_fit = t_pred = 0.0
    fbs = {}
    for t, (col, _) in TARGETS.items():
        f = dict(fs, **({"w_emb": params[t]["w_emb"]} if params[t].get("w_emb") is not None else {}))
        key = tuple(sorted(f.items()))
        with Timer() as tm:
            if key not in fbs:
                fb = FeatureBuilder(f).fit(tr)
                fbs[key] = (fb, fb.transform(tr, emb_tr))
            fb, Xtr = fbs[key]
            est = make_estimator({"model": model, "C": params[t]["C"], "class_weight": "balanced" if t == "issue" else None}).fit(Xtr, yv(tr, col))
        t_fit += tm.s
        with Timer() as tm:
            Xva = fb.transform(va, emb_va)
            out[col] = est.predict(Xva)
            if return_scores:
                sc[t] = scores(est, Xva)
        t_pred += tm.s
    out["actionable"] = out["actionable"].astype(int)
    return (out, t_fit, t_pred, sc) if return_scores else (out, t_fit, t_pred)


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    sp = splits(df)
    tr, va = sp["main"]
    emb = EmbStore(EMB_TAG)
    E_tr, E_va = emb.get(tr.feedback_id), emb.get(va.feedback_id)
    (RESULTS / "val_predictions").mkdir(exist_ok=True)
    results = {"split_sizes": {k: [len(a), len(b)] for k, (a, b) in sp.items()}, "experiments": {}}

    # organisers' baseline on the same validation rows
    with Timer() as tm:
        bp = baseline_predict(va, tax)
    results["experiments"]["BASELINE_organisers_keywords"] = {"metrics": eval_slices(va, bp, tr), "fit_s": 0.0, "predict_s": tm.s}
    bp.assign(feedback_id=va.feedback_id).to_csv(RESULTS / "val_predictions" / "BASELINE.csv", index=False)
    print("BASELINE", round(results["experiments"]["BASELINE_organisers_keywords"]["metrics"]["all"]["classification_score"], 4), flush=True)

    for name, fs in FEATURE_SETS.items():
        fam = name[0]
        uses_emb = fs.get("emb", False)
        for model in MODELS[fam]:
            exp = f"{name}|{model}"
            t0 = time.perf_counter()
            w_grid = (0.5, 1.0, 2.0) if (fam == "C" and model == "svm") else ((1.0,) if fam == "C" else (None,))
            params = inner_cv_select(fs, model, tr, E_tr if uses_emb else None, w_grid)
            t_tune = time.perf_counter() - t0
            pred, t_fit, t_pred = fit_predict(fs, model, params, tr, va, E_tr if uses_emb else None, E_va if uses_emb else None)
            m = eval_slices(va, pred, tr)
            results["experiments"][exp] = {"params": params, "metrics": m, "tune_s": t_tune, "fit_s": t_fit, "predict_s": t_pred,
                                           "uses_embeddings": uses_emb}
            pred.assign(feedback_id=va.feedback_id).to_csv(RESULTS / "val_predictions" / f"{exp.replace('|', '__')}.csv", index=False)
            a = m["all"]
            print(f"{exp:28s} cls={a['classification_score']:.4f} issF1={a['issue_macro_f1']:.4f} sevF1={a['severity_weighted_f1']:.4f} "
                  f"actF1={a['actionable_f1']:.4f} all3={a['all_three_correct']:.3f} dedup={m['dedup']['classification_score']:.4f} "
                  f"fit={t_fit:.1f}s tune={t_tune:.0f}s {params}", flush=True)
            jdump(results, RESULTS / "abc_results.json")


if __name__ == "__main__":
    main()
