"""Build experiment_results.csv, classification_metrics.json and independent_eval_summary.csv from the saved results.

Official-validation numbers (weeks 1-10 -> 11-13, official labels) and independent-sample numbers (AI reference labels,
estimates only) are kept in clearly separated columns.

Run: python FULL_CODE/experiments/14_build_reports.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, jdump  # noqa: E402

ABC2IND = lambda k: k  # noqa: E731  (independent-eval keys keep the '|' separator)
DE2IND = {
    "D0 tfidf direct, no rules": "D0_tfidf_norules", "D2 tfidf direct + all rules": "D2_tfidf_rules",
    "D2 tfidf direct + all rules + critical_harm": "D2h_tfidf_rules_harm", "D3 tfidf decomposed sev+act + all rules": "D3_tfidf_decomp",
    "D4 hybrid direct + all rules": "D4_hybrid_rules", "D5 hybrid decomposed sev+act + all rules": "D5_hybrid_decomp",
    "D6 e5+meta LR decomposed + all rules": "D6_e5_decomp", "D7 tfidf direct sev + decomposed act + all rules": "D7_tfidf_final",
    "D8 hybrid direct sev + decomposed act + all rules": "D8_hybrid_final",
}
ROLL = {"D0 tfidf direct, no rules": "tfidf_direct_norules", "D2 tfidf direct + all rules": "tfidf_direct_rules",
        "D3 tfidf decomposed sev+act + all rules": "tfidf_decomposed_rules", "D5 hybrid decomposed sev+act + all rules": "hybrid_decomposed_rules",
        "D6 e5+meta LR decomposed + all rules": "e5_lr_decomposed_rules", "D7 tfidf direct sev + decomposed act + all rules": "tfidf_directsev_decact_rules",
        "D8 hybrid direct sev + decomposed act + all rules": "hybrid_directsev_decact_rules"}


def main() -> None:
    abc = json.loads((RESULTS / "abc_results.json").read_text(encoding="utf-8"))
    de = json.loads((RESULTS / "de_results.json").read_text(encoding="utf-8"))
    ind = json.loads((RESULTS / "independent_eval_results.json").read_text(encoding="utf-8"))["results"]
    fs = RESULTS / "independent_eval_final_saved_model.json"
    if fs.exists():  # committed model (= D9 tfidf_final + critical_harm) scored on the same sample
        f = json.loads(fs.read_text(encoding="utf-8"))
        ind["D9_tfidf_final_harm_COMMITTED"] = {"all": f["all"], **{f"lang_{l}": f[f"lang_{l}"] for l in ("en", "hi", "ta", "mr")}}
    DE2IND["D9 tfidf_final + critical_harm"] = "D9_tfidf_final_harm_COMMITTED"
    bench = json.loads((RESULTS / "cpu_benchmark.json").read_text(encoding="utf-8")) if (RESULTS / "cpu_benchmark.json").exists() else {"runs": []}
    runs = {(r["scenario"], r.get("n_req")): r for r in bench["runs"] if "error" not in r}
    full_tfidf = runs.get(("tfidf_pipeline_load_classify", 0), {})
    emb_all = json.loads((ROOT / "work" / "emb_onnx-int8_query_all.json").read_text())

    def cpu_note(uses_emb: bool, fit_s: float) -> tuple[str, str]:
        if uses_emb:
            return (f"fit {fit_s:.1f}s + E5 INT8 embed ~{39769 / emb_all['records_per_second']:.0f}s/39,769 rows "
                    f"({emb_all['records_per_second']} rec/s, 6 thr)", f"~{(full_tfidf.get('peak_ram_mb', 715) + emb_all['peak_rss_mb']):.0f} MB (est.)")
        if full_tfidf:
            return f"fit {fit_s:.1f}s; classify 39,769 rows {full_tfidf['classify_s']}s", f"{full_tfidf['peak_ram_mb']} MB"
        return f"fit {fit_s:.1f}s", "n/a"

    rows = []

    def add(name, fam, m, fit_s, uses_emb, ind_key=None, rolling=None, notes=""):
        a, d = m["all"], m["dedup"]
        cpu, ram = cpu_note(uses_emb, fit_s) if fam != "baseline" else ("keyword rules, <1s", "<200 MB")
        r = {"experiment": name, "family": fam, "status": "completed",
             "val_n": a["n"], "issue_accuracy": a["issue_accuracy"], "issue_macro_f1": a["issue_macro_f1"],
             "severity_accuracy": a["severity_accuracy"], "severity_weighted_f1": a["severity_weighted_f1"],
             "actionable_accuracy": a["actionable_accuracy"], "actionable_f1": a["actionable_f1"],
             "classification_score": a["classification_score"], "all_labels_correct": a["all_three_correct"],
             "high_or_critical_recall": a["high_or_critical_recall"], "critical_recall": a["critical_recall"],
             "dangerous_underestimated_rate": a["dangerous_underestimated_rate"],
             "actionable_precision": a["actionable_precision"], "actionable_recall": a["actionable_recall"],
             "actionable_fpr": a["actionable_fpr"], "actionable_fnr": a["actionable_fnr"],
             "dedup_n": d["n"], "dedup_classification_score": d["classification_score"],
             "rare_classes_mean_f1": m["rare_classes"]["mean_f1"],
             **{f"lang_{l}_classification_score": m[f"lang_{l}"]["classification_score"] for l in ("en", "hi", "ta", "mr")},
             **{f"lang_{l}_all3": m[f"lang_{l}"]["all_three_correct"] for l in ("en", "hi", "ta", "mr")},
             **{f"{c}_classification_score": m[c]["classification_score"] for c in ("ch_online_review", "ch_in_app", "ch_staff_shift_note", "ch_call_centre_ticket")},
             "rolling_mean_classification_score": (sum(v["classification_score"] for v in rolling.values()) / len(rolling)) if rolling else None,
             "cpu_runtime": cpu, "peak_ram": ram, "offline_compliant": "yes",
             "uses_indic_e5": uses_emb, "notes": notes}
        if ind_key and ind_key in ind:
            i = ind[ind_key]["all"]
            r.update({"IND_n": i["n"], "IND_issue_agreement": i["issue_accuracy"], "IND_issue_macro_f1": i["issue_macro_f1"],
                      "IND_severity_agreement": i["severity_accuracy"], "IND_severity_weighted_f1": i["severity_weighted_f1"],
                      "IND_actionable_agreement": i["actionable_accuracy"], "IND_actionable_f1": i["actionable_f1"],
                      "IND_classification_score_estimate": i["classification_score"], "IND_all_three_agreement": i["all_three_correct"],
                      **{f"IND_lang_{l}_all3": ind[ind_key][f"lang_{l}"]["all_three_correct"] for l in ("en", "hi", "ta", "mr")}})
        rows.append(r)

    for k, v in abc["experiments"].items():
        if k.startswith("BASELINE"):
            add("BASELINE organisers keywords (baseline.py)", "baseline", v["metrics"], 0.0, False, "BASELINE_organisers_keywords")
        else:
            fam = {"A": "A tfidf", "B": "B indic-e5", "C": "C hybrid"}[k[0]]
            add(k, fam, v["metrics"], v["fit_s"], v.get("uses_embeddings", False), ABC2IND(k), notes=f"params={v['params']}")
    for k, v in de.items():
        if not k.startswith(("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9")) or "metrics" not in v:
            continue
        uses = v["config"]["features"].get("emb", False)
        add(k, "D policy rules", v["metrics"], v["fit_s"], uses, DE2IND.get(k), de["rolling"].get(ROLL.get(k, ""), None),
            notes=f"rules={v['rules']}; violations={v['policy_violations']}")
    for k, v in de.items():
        if k.startswith("E route") or k.startswith("E per-target"):
            m = v["metrics"]
            frac = v.get("frac_embedded")
            add(k, "E confidence hybrid", m, 0.0, True, "E_confidence_routed" if "20%" in k else None,
                notes=f"fraction of val rows sent to embedding model={frac}" if frac is not None else "issue from hybrid, sev/act from tfidf")
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(4)
    untested = pd.DataFrame([
        {"experiment": "Lightweight fine-tuning of Indic-E5", "family": "optional", "status": "not run",
         "notes": "Frozen E5 alone scored 0.79-0.81 vs 0.93 for TF-IDF; hybrid gain was +0.004-0.008. Fine-tuning a 47M model on 2,250 rows "
                  "on a 4-core laptop CPU was judged poor value vs. risk of overfitting; not attempted."},
        {"experiment": "Alternative multilingual embedding models", "family": "optional", "status": "not run",
         "notes": "Not needed: the bottleneck is label-convention ambiguity, not language coverage (see error_analysis.md)."},
        {"experiment": "Per-category confidence thresholds (Experiment E)", "family": "E confidence hybrid", "status": "not run",
         "notes": "Global thresholds already showed no gain beyond the plain hybrid; per-category thresholds would be fitted on ~10 rows per class."},
    ])
    df = pd.concat([df, untested], ignore_index=True)
    df.to_csv(RESULTS / "experiment_results.csv", index=False)
    jdump({"official_validation": {"split": "train weeks 1-10 (n=%d) -> validate weeks 11-13 (n=%d)" % tuple(abc["split_sizes"]["main"]),
                                   "abc": abc["experiments"], "de": {k: v for k, v in de.items() if isinstance(v, dict) and "metrics" in v},
                                   "rolling": de["rolling"], "critical_harm_test": de.get("critical_harm_test")},
           "independent_ai_labelled_estimates": {"NOTE": "AI-generated reference labels; agreement estimates, NOT official accuracy.",
                                                 "results": ind}}, RESULTS / "classification_metrics.json")
    keep = ["experiment", "classification_score", "all_labels_correct", "rolling_mean_classification_score", "IND_classification_score_estimate",
            "IND_all_three_agreement", "IND_issue_agreement", "IND_severity_agreement", "IND_actionable_agreement"]
    print(df[keep].dropna(subset=["classification_score"]).sort_values("classification_score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
