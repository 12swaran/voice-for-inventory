"""Handover checks for the selected engine (TF-IDF + linear SVM + policy rules, v1.1). Official labels only, except the clearly
separated independent AI-reference estimate in section B/C.

A. Leakage audit
   A1 id / week separation of every fold; labels exist only for weeks 1-13
   A2 exact (normalised) duplicates of training texts inside validation + score without them
   A3 near-duplicates (char TF-IDF cosine fitted on the training fold only) + score on genuinely novel rows
   A4 harness test: scramble validation labels before fitting -> predictions must be identical
   A5 static scan: which files read which label files; independent-label hash
   A6 texts that contain taxonomy ids (label strings leaking into input)
B. Per-language performance (EN / Hinglish / Tamil / Marathi): main split + bootstrap 95% CI, rolling folds, independent estimate
C. High / critical severity recall: per fold, per language, confusion matrix, list of missed rows
D. needs_review threshold on issue_margin from the official weeks 11-13 validation (20th percentile), with accuracy above/below
E. Official evaluate.py (unmodified copy in pack/) on the main-split predictions of the final engine

Run: python FULL_CODE/experiments/17_handover_checks.py      ->  results/handover_checks.json + handover_checks_log.txt
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, ROOT, jdump, load_prepared, load_taxonomy, splits  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from vos_classifier.features import clean_text  # noqa: E402
from vos_classifier.metrics import summarize  # noqa: E402
from vos_classifier.model import VoSClassifier  # noqa: E402
from vos_classifier.pipeline import FINAL_CONFIG  # noqa: E402

LANGS = {"en": "English", "hi": "Hinglish", "ta": "Tamil (transliterated)", "mr": "Marathi (transliterated)"}
KEYS = ("n", "classification_score", "issue_macro_f1", "issue_accuracy", "severity_weighted_f1", "actionable_f1", "all_three_correct",
        "high_or_critical_recall", "critical_recall")
SEV = ["low", "medium", "high", "critical"]
RANK = {s: i for i, s in enumerate(SEV)}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


def pick(m: dict) -> dict:
    return {k: (round(m[k], 4) if isinstance(m.get(k), float) else m.get(k)) for k in KEYS}


def truth_of(df):
    return df[["issue_type_id", "severity", "actionable"]].astype({"actionable": int})


def fit_predict(tr, va, tax):
    clf = VoSClassifier(json.loads(json.dumps(FINAL_CONFIG))).fit(tr, tax)
    return clf, clf.predict(va)


def boot_ci(truth, pred, n=500, seed=23):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(truth))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        vals.append(summarize(truth.iloc[s].reset_index(drop=True), pred.iloc[s].reset_index(drop=True))["classification_score"])
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def severity_block(truth, pred) -> dict:
    t = truth.severity.map(RANK).to_numpy()
    p = pred.severity.map(RANK).to_numpy()
    d = {"n": int(len(t))}
    for name, tm, ok in (("high", t == 2, p >= 2), ("critical", t == 3, p == 3), ("high_or_critical", t >= 2, p >= 2)):
        d[f"n_true_{name}"] = int(tm.sum())
        d[f"recall_{name}"] = round(float(ok[tm].mean()), 4) if tm.any() else None
    d["critical_predicted_as_high"] = int(((t == 3) & (p == 2)).sum())
    d["high_or_critical_predicted_low_or_medium"] = int(((t >= 2) & (p < 2)).sum())
    ph = p >= 2
    d["precision_high_or_critical"] = round(float((t[ph] >= 2).mean()), 4) if ph.any() else None
    pc = p == 3
    d["precision_critical"] = round(float((t[pc] == 3).mean()), 4) if pc.any() else None
    d["n_pred_critical"] = int(pc.sum())
    return d


def main() -> None:
    df = load_prepared()
    tax = load_taxonomy()
    sp = splits(df)
    out = {"engine": "TF-IDF + linear SVM + policy rules v1.1", "config": FINAL_CONFIG}

    # ---------------------------------------------------------------------------------------------- A. leakage
    A = {}
    lab = pd.read_csv(DATA / "feedback_labels_train.csv")
    lw = df.set_index("feedback_id").loc[lab.feedback_id, "week"]
    A["A1_label_weeks"] = {"min": int(lw.min()), "max": int(lw.max()), "n_labels": int(len(lab)),
                           "labelled_rows_in_weeks_14_26": int((lw >= 14).sum())}
    folds = {}
    for f, (tr, va) in sp.items():
        folds[f] = {"train_weeks": [int(tr.week.min()), int(tr.week.max())], "val_weeks": [int(va.week.min()), int(va.week.max())],
                    "n_train": int(len(tr)), "n_val": int(len(va)), "id_overlap": int(len(set(tr.feedback_id) & set(va.feedback_id))),
                    "week_overlap": int(len(set(tr.week) & set(va.week)))}
    A["A1_folds"] = folds
    log("A1 label weeks", A["A1_label_weeks"])
    log("A1 folds (id_overlap / week_overlap must be 0):", {f: (v["id_overlap"], v["week_overlap"]) for f, v in folds.items()})

    tr, va = sp["main"]
    clf, pred = fit_predict(tr, va, tax)
    T = truth_of(va)
    P = pred.loc[va.index, ["issue_type_id", "severity", "actionable"]]
    base = summarize(T, P)
    dup = va.norm.isin(set(tr.norm)).to_numpy()
    A["A2_exact_duplicates"] = {"val_rows": int(len(va)), "val_rows_whose_text_appears_in_train": int(dup.sum()),
                                "score_all": round(base["classification_score"], 4),
                                "score_without_duplicates": round(summarize(T[~dup], P[~dup])["classification_score"], 4),
                                "n_without_duplicates": int((~dup).sum()),
                                "duplicate_rows_label_identical_to_train_copy": None}
    # are duplicate texts labelled identically? (README: identical texts carry the same issue type)
    trm = tr.groupby("norm").issue_type_id.agg(lambda s: s.mode().iloc[0])
    same = (va.loc[dup, "issue_type_id"].to_numpy() == va.loc[dup, "norm"].map(trm).to_numpy())
    A["A2_exact_duplicates"]["duplicate_rows_label_identical_to_train_copy"] = round(float(same.mean()), 4) if dup.any() else None
    log("A2 exact duplicates", A["A2_exact_duplicates"])

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True).fit(tr.text.map(clean_text))
    Xt, Xv = vec.transform(tr.text.map(clean_text)), vec.transform(va.text.map(clean_text))
    mx = np.asarray((Xv @ Xt.T).max(axis=1).todense()).ravel()
    bins = {}
    for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.99), (0.99, 1.01)):
        m = (mx >= lo) & (mx < hi)
        bins[f"{lo:.2f}-{min(hi, 1):.2f}"] = {"n": int(m.sum()), **({"issue_accuracy": round(float((T.issue_type_id[m] == P.issue_type_id[m]).mean()), 4),
                                                                   "all_three": round(float(((T[m] == P[m]).all(axis=1)).mean()), 4)} if m.any() else {})}
    novel = mx < 0.8
    A["A3_near_duplicates"] = {"similarity": "max char-TF-IDF cosine of each validation row to any training row (vectoriser fit on training fold only)",
                               "bins": bins, "n_novel_lt_0.8": int(novel.sum()),
                               "score_novel_lt_0.8": round(summarize(T[novel], P[novel])["classification_score"], 4),
                               "all_three_novel_lt_0.8": round(float(((T[novel] == P[novel]).all(axis=1)).mean()), 4)}
    log("A3 near duplicates", A["A3_near_duplicates"])

    # A4 scramble validation labels in the frame before re-running the fold -> predictions must not change
    df2 = df.copy()
    vm = df2.labelled & (df2.week >= 11) & (df2.week <= 13)
    rng = np.random.default_rng(0)
    for c in ("issue_type_id", "severity", "actionable"):
        df2.loc[vm, c] = rng.permutation(df2.loc[vm, c].to_numpy())
    tr2, va2 = splits(df2)["main"]
    _, pred2 = fit_predict(tr2, va2, tax)
    A["A4_scrambled_val_labels_predictions_identical"] = bool(
        (pred2.loc[va2.index, ["issue_type_id", "severity", "actionable"]].to_numpy() == P.to_numpy()).all())
    log("A4 predictions unchanged after scrambling validation labels:", A["A4_scrambled_val_labels_predictions_identical"])

    # A5 static scan of label readers
    readers = {"feedback_labels_train.csv": [], "independent_test_labels.csv": []}
    for p in sorted((ROOT / "FULL_CODE").rglob("*.py")):
        s = p.read_text(encoding="utf-8", errors="ignore")
        for k in readers:
            if k in s:
                readers[k].append(str(p.relative_to(ROOT)).replace("\\", "/"))
    ih = hashlib.sha256((ROOT / "independent_eval" / "independent_test_labels.csv").read_bytes()).hexdigest()
    frozen = (ROOT / "independent_eval" / "independent_test_labels.sha256").read_text().split()[0]
    A["A5_label_readers"] = readers
    A["A5_independent_labels_hash_unchanged"] = ih == frozen
    log("A5 independent label hash unchanged:", ih == frozen)
    log("A5 files that read independent_test_labels.csv:", readers["independent_test_labels.csv"])

    tid = re.compile(r"\b(?:IT[0-3]\d|NI0[1-3])\b")
    A["A6_texts_containing_taxonomy_ids"] = int(df.text.str.contains(tid).sum())
    from vos_classifier.features import META_NAMES
    A["A6_model_inputs"] = {"text_features": "word 1-2gram + char_wb 2-5gram TF-IDF of cleaned text",
                            "meta_features": META_NAMES,
                            "not_used": ["feedback_id", "created_at / week / date", "raw store_id value", "store attributes", "any label"]}
    log("A6 texts containing taxonomy ids:", A["A6_texts_containing_taxonomy_ids"])
    out["A_leakage"] = A

    # ---------------------------------------------------------------------------------------------- B/C official
    B, C = {"official_main": {}, "official_rolling": {}}, {"official": {}}
    B["official_main"]["all"] = pick(base) | {"ci95": boot_ci(T.reset_index(drop=True), P.reset_index(drop=True))}
    C["official"]["main"] = {"all": severity_block(T, P)}
    for lg in LANGS:
        m = (va.lang == lg).to_numpy()
        B["official_main"][lg] = pick(summarize(T[m], P[m])) | {"ci95": boot_ci(T[m].reset_index(drop=True), P[m].reset_index(drop=True))}
        C["official"]["main"][lg] = severity_block(T[m], P[m])
    cm = pd.crosstab(T.severity, P.severity).reindex(index=SEV, columns=SEV, fill_value=0)
    C["official"]["main_confusion_rows_true_cols_pred"] = cm.to_dict(orient="index")
    miss = (T.severity.map(RANK) >= 2) & (P.severity.map(RANK) < T.severity.map(RANK))
    C["official"]["main_missed_high_or_critical"] = [
        {"feedback_id": va.at[i, "feedback_id"], "lang": va.at[i, "lang"], "channel": va.at[i, "channel"], "true": f"{T.at[i, 'issue_type_id']}/{T.at[i, 'severity']}",
         "pred": f"{P.at[i, 'issue_type_id']}/{P.at[i, 'severity']}", "text": va.at[i, "text"][:220]} for i in va.index[miss.to_numpy()]]
    log("B main split", B["official_main"]["all"])
    for lg in LANGS:
        log(f"   {LANGS[lg]:26s}", B["official_main"][lg])
    log("C main severity", C["official"]["main"]["all"])
    log("C main confusion (rows=true, cols=pred)\n" + cm.to_string())

    for f, (trf, vaf) in sp.items():
        if f == "main":
            continue
        _, pf = fit_predict(trf, vaf, tax)
        Tf, Pf = truth_of(vaf), pf.loc[vaf.index, ["issue_type_id", "severity", "actionable"]]
        B["official_rolling"][f] = {"all": pick(summarize(Tf, Pf))}
        C["official"][f] = {"all": severity_block(Tf, Pf)}
        for lg in LANGS:
            m = (vaf.lang == lg).to_numpy()
            B["official_rolling"][f][lg] = pick(summarize(Tf[m], Pf[m]))
            C["official"][f][lg] = severity_block(Tf[m], Pf[m])
    allf = ["main"] + list(B["official_rolling"])
    getb = lambda f, lg: B["official_main"][lg] if f == "main" else B["official_rolling"][f][lg]  # noqa: E731
    B["official_fold_mean"] = {lg: {k: round(float(np.mean([getb(f, lg)[k] for f in allf if getb(f, lg)[k] is not None])), 4)
                                    for k in ("classification_score", "issue_macro_f1", "severity_weighted_f1", "actionable_f1", "all_three_correct",
                                              "high_or_critical_recall")} | {"n_total": int(sum(getb(f, lg)["n"] for f in allf))}
                               for lg in ["all", *LANGS]}
    C["official_pooled_over_folds"] = {}
    for lg in ["all", *LANGS]:
        blocks = [C["official"][f][lg] for f in allf]
        pooled = {}
        for nm in ("high", "critical", "high_or_critical"):
            n = sum(b[f"n_true_{nm}"] for b in blocks)
            hit = sum(round((b[f"recall_{nm}"] or 0) * b[f"n_true_{nm}"]) for b in blocks)
            pooled[nm] = {"n_true": n, "caught": hit, "recall": round(hit / n, 4) if n else None}
        C["official_pooled_over_folds"][lg] = pooled
    log("B fold mean by language", B["official_fold_mean"])
    log("C pooled over 4 folds", C["official_pooled_over_folds"])

    # ---------------------------------------------------------------------------------------------- D. review threshold
    marg = pred.loc[va.index, "issue_margin"].to_numpy()
    thr = float(np.round(np.percentile(marg, 20), 3))
    low = marg < thr
    ok = (T.issue_type_id.to_numpy() == P.issue_type_id.to_numpy())
    out["D_review_margin"] = {"threshold": thr, "rule": "20th percentile of issue_margin on official weeks 11-13 validation (model trained on weeks 1-10)",
                              "share_flagged": round(float(low.mean()), 4), "issue_accuracy_flagged": round(float(ok[low].mean()), 4),
                              "issue_accuracy_not_flagged": round(float(ok[~low].mean()), 4),
                              "share_of_all_issue_errors_in_flagged": round(float((~ok & low).sum() / max(1, (~ok).sum())), 4)}
    log("D review margin", out["D_review_margin"])

    # ---------------------------------------------------------------------------------------------- E. official evaluator
    tmp = ROOT / "work" / "official_eval"
    tmp.mkdir(parents=True, exist_ok=True)
    pc = tmp / "pred_FINAL_ENGINE_v1.1.csv"
    P.assign(feedback_id=va.feedback_id.values)[["feedback_id", "issue_type_id", "severity", "actionable"]].to_csv(pc, index=False)
    vt = tmp / "val_w11_13_truth.csv"
    lab[lab.feedback_id.isin(va.feedback_id)].to_csv(vt, index=False)
    ef = tmp / "empty_flags.csv"
    ef.write_text("as_of_week_start,store_id,issue_type_id,confidence,evidence_feedback_ids\n")
    import shutil
    shutil.copy(DATA / "emerging_incidents_train.csv", tmp / "val_w11_13_incidents.csv")
    oj = tmp / "score_FINAL_ENGINE_v1.1.json"
    r = subprocess.run([sys.executable, str(ROOT / "pack" / "evaluate.py"), "--submission", str(pc), "--truth", str(vt), "--feedback",
                        str(DATA / "feedback.csv"), "--stores", str(DATA / "store_master.csv"), "--flags", str(ef), "--out", str(oj)],
                       capture_output=True, text=True)
    if r.returncode == 0:
        ev = json.loads(oj.read_text())
        out["E_official_evaluator_main_split"] = {k: ev.get(k) for k in ("classification_score", "issue_type_macro_f1", "severity_weighted_f1",
                                                                          "actionable_f1", "n_scored", "precision_statement")}
        log("E official evaluate.py (weeks 1-10 -> 11-13):", out["E_official_evaluator_main_split"])
    else:
        out["E_official_evaluator_main_split"] = {"error": r.stderr[-800:]}
        log("E official evaluator FAILED", r.stderr[-800:])

    # ---------------------------------------------------------------------------------------------- independent estimate
    ref = pd.read_csv(ROOT / "independent_eval" / "independent_test_labels.csv")
    S = df.set_index("feedback_id").loc[ref.feedback_id].reset_index()
    S.index = ref.index
    clf_all = VoSClassifier(json.loads(json.dumps(FINAL_CONFIG))).fit(df[df.labelled], tax)
    PS = clf_all.predict(S)[["issue_type_id", "severity", "actionable"]]
    TS = ref.rename(columns={"ref_issue_type_id": "issue_type_id", "ref_severity": "severity", "ref_actionable": "actionable"})[
        ["issue_type_id", "severity", "actionable"]].astype({"actionable": int})
    B["independent_ai_reference_ESTIMATE"] = {"all": pick(summarize(TS, PS))}
    C["independent_ai_reference_ESTIMATE"] = {"all": severity_block(TS, PS)}
    for lg in LANGS:
        m = (S.lang == lg).to_numpy()
        B["independent_ai_reference_ESTIMATE"][lg] = pick(summarize(TS[m], PS[m]))
        C["independent_ai_reference_ESTIMATE"][lg] = severity_block(TS[m], PS[m])
    log("B independent ESTIMATE", B["independent_ai_reference_ESTIMATE"])
    log("C independent ESTIMATE", C["independent_ai_reference_ESTIMATE"]["all"])
    out["B_per_language"] = B
    out["C_severity_recall"] = C
    jdump(out, RESULTS / "handover_checks.json")
    (RESULTS / "handover_checks_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
