"""Collect every Hugging Face (Indic-E5) experiment result into one presentation folder for the judges.

    python FULL_CODE/experiments/19_hf_presentation_pack.py   ->  presentation/hugging_face_experiments/

Copies the raw result files (unchanged) and builds summary tables from them. Nothing is re-computed, so the numbers are
exactly the ones produced by experiments 03, 04, 05, 05b, 05c, 07, 08, 11, 12 and 16-18.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT  # noqa: E402

OUT = ROOT / "presentation" / "hugging_face_experiments"
RAW = OUT / "raw_results"


def r4(x):
    return None if x is None else round(float(x), 4)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    copy = ["abc_results.json", "abc_log.txt", "de_results.json", "de_log.txt", "optional_e5_variants.json", "cpu_benchmark.json",
            "cpu_benchmark_log.txt", "independent_eval_results.json", "independent_disagreements.json", "independent_disagreements_log.txt",
            "val_disagreements_tfidf_vs_e5.csv", "official_evaluator_results.json", "error_analysis_data.json", "severity_rule_check.json",
            "severity_recall_tfidf.json", "handover_checks.json", "experiment_results.csv", "classification_metrics.json"]
    copied = []
    for f in copy:
        if (RESULTS / f).exists():
            shutil.copy(RESULTS / f, RAW / f)
            copied.append(f)
    vp = RAW / "val_predictions"
    vp.mkdir(exist_ok=True)
    for f in (RESULTS / "val_predictions").glob("*.csv"):
        if any(t in f.name for t in ("B_e5", "C_hybrid", "hybrid", "e5", "A_word+char+meta", "tfidf_directsev", "BASELINE")):
            shutil.copy(f, vp / f.name)
    for f in (ROOT / "work").glob("emb_*.json"):
        shutil.copy(f, RAW / f.name)          # embedding run metadata (model revision, speed, RAM)
    ind = ROOT / "independent_eval" / "independent_predictions_all_models.csv"
    if ind.exists():
        shutil.copy(ind, RAW / ind.name)

    abc = json.loads((RESULTS / "abc_results.json").read_text(encoding="utf-8"))["experiments"]
    de = json.loads((RESULTS / "de_results.json").read_text(encoding="utf-8"))
    rows = []
    for k, v in abc.items():
        a = v.get("metrics", {}).get("all", {})
        fam = "baseline" if k.startswith("BASELINE") else {"A": "TF-IDF", "B": "Indic-E5 frozen", "C": "Hybrid TF-IDF + Indic-E5"}[k[0]]
        rows.append({"stage": "A/B/C pure ML (no rules)", "experiment": k, "family": fam, "classification_score": r4(a.get("classification_score")),
                     "issue_macro_f1": r4(a.get("issue_macro_f1")), "severity_weighted_f1": r4(a.get("severity_weighted_f1")),
                     "actionable_f1": r4(a.get("actionable_f1")), "all_three_correct": r4(a.get("all_three_correct")),
                     "high_or_critical_recall": r4(a.get("high_or_critical_recall")), "fit_s": r4(v.get("fit_s"))})
    for k, v in de.items():
        if not isinstance(v, dict) or "metrics" not in v:
            continue
        a = v["metrics"]["all"]
        fam = "Hybrid TF-IDF + Indic-E5" if "hybrid" in k.lower() or k.startswith("E ") else "Indic-E5 frozen" if "e5" in k.lower() else "TF-IDF"
        rows.append({"stage": "D/E with policy rules (v1.0 rules)", "experiment": k, "family": fam, "classification_score": r4(a.get("classification_score")),
                     "issue_macro_f1": r4(a.get("issue_macro_f1")), "severity_weighted_f1": r4(a.get("severity_weighted_f1")),
                     "actionable_f1": r4(a.get("actionable_f1")), "all_three_correct": r4(a.get("all_three_correct")),
                     "high_or_critical_recall": r4(a.get("high_or_critical_recall")), "fit_s": r4(v.get("fit_s"))})
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "table1_official_validation_weeks11-13.csv", index=False)

    # rolling folds: TF-IDF vs hybrid with the same rules
    roll = []
    ch = de.get("critical_harm_test", {})
    for name, folds in ch.items():
        for f, m in folds.items():
            roll.append({"config": name, "fold": f, **{k: r4(v) for k, v in m.items()}})
    t2 = pd.DataFrame(roll)
    t2.to_csv(OUT / "table2_rolling_folds_tfidf_vs_hybrid.csv", index=False)

    # independent AI-reference estimate
    ie = json.loads((RESULTS / "independent_eval_results.json").read_text(encoding="utf-8"))["results"]
    rows = []
    for k, v in ie.items():
        a = v.get("all", v)
        rows.append({"model": k, "classification_score_ESTIMATE": r4(a.get("classification_score")), "issue_macro_f1": r4(a.get("issue_macro_f1")),
                     "severity_weighted_f1": r4(a.get("severity_weighted_f1")), "actionable_f1": r4(a.get("actionable_f1")),
                     "all_three_agreement": r4(a.get("all_three_correct")),
                     **{f"{lg}_classification": r4(v.get(f"lang_{lg}", {}).get("classification_score")) for lg in ("en", "hi", "ta", "mr")}})
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "table3_independent_ai_reference_ESTIMATES.csv", index=False)

    # E5 variants
    o = json.loads((RESULTS / "optional_e5_variants.json").read_text(encoding="utf-8"))
    rows = []
    for k, v in o.items():
        if k == "int8_vs_fp32_cosine":
            continue
        for mk, mv in v.items():
            if isinstance(mv, dict) and "official_val" in mv:
                rows.append({"variant": k, "model": mk, "official_val_classification": r4(mv["official_val"].get("classification_score")),
                             "independent_ESTIMATE_classification": r4(mv.get("independent_agreement", {}).get("classification_score")),
                             "embed_s_3000_rows": v.get("embed_meta_labelled", {}).get("embed_seconds")})
    t4 = pd.DataFrame(rows)
    t4.to_csv(OUT / "table4_e5_prefix_and_quantisation_variants.csv", index=False)

    # CPU
    cb = json.loads((RESULTS / "cpu_benchmark.json").read_text(encoding="utf-8"))
    t5 = pd.DataFrame(cb["runs"])
    t5.to_csv(OUT / "table5_cpu_benchmark.csv", index=False)
    (OUT / "hardware.json").write_text(json.dumps(cb["hardware"], indent=2), encoding="utf-8")
    (OUT / "MANIFEST.json").write_text(json.dumps({"copied_result_files": copied, "tables": sorted(p.name for p in OUT.glob("table*.csv"))}, indent=2),
                                       encoding="utf-8")
    print(f"wrote {OUT} : {len(copied)} raw files, tables: {[len(t) for t in (t1, t2, t3, t4, t5)]} rows")
    print(t3.sort_values("classification_score_ESTIMATE", ascending=False).head(8).to_string(index=False))
    print(t4.to_string(index=False))


if __name__ == "__main__":
    main()
