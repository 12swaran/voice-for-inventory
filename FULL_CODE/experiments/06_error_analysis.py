"""Phase 8 - error analysis on the week 11-13 validation predictions (official labels only).

Reads results/val_predictions/DE_*.csv and writes results/error_analysis_data.json + error example CSVs.
The narrative report (error_analysis.md) is written from these numbers.

Run: python FULL_CODE/experiments/06_error_analysis.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, jdump  # noqa: E402

PATTERNS = {
    "negation": r"\bnot\b|\bno\b|nahi|nahin|nhi|illa|illai|nahi|navhta|navhti|nai\b|never|kabhi nahi",
    "multi_issue": r"\balso\b|\baur\b|\bplus\b|\bvera\b|\btyat\b|\bani\b.*\bpan\b|upar se",
    "short_<=6_words": None,
    "refund_vs_billing": r"refund|wapas|parat|thirumba|bill|charged|extra",
    "payment_vs_app": r"payment|pay|upi|debit|app|crash|error",
    "staff": r"staff|cashier|guard|helper|rude|attitude|shout|abus|shivya|gaali|oradla|thimiru",
    "hygiene_vs_contamination": r"cockroach|rat|chuha|eli|undir|insect|worm|keed|glass|kaanch|stone|hair|pin|smell|badbu|naatram",
    "praise_with_complaint_words": None,
    "critical_harm_words": r"hospital|doctor|stitch|injur|vomit|ulti|sick|beemar|infection|rash|allerg|reaction|poison|swallow|chot",
    "store_missing": None,
}


def main() -> None:
    out = {}
    for nm in ("tfidf_directsev_decact_rules", "hybrid_directsev_decact_rules", "tfidf_decomposed_rules", "hybrid_decomposed_rules",
               "e5_lr_decomposed_rules", "tfidf_direct_norules"):
        p = RESULTS / "val_predictions" / f"DE_{nm}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["ok_issue"] = d.issue_type_id == d.true_issue
        d["ok_sev"] = d.severity == d.true_sev
        d["ok_act"] = d.actionable == d.true_act
        d["ok_all"] = d.ok_issue & d.ok_sev & d.ok_act
        d["nw"] = d.text.str.split().str.len()
        r = {"n": len(d), "errors": {"issue": int((~d.ok_issue).sum()), "severity": int((~d.ok_sev).sum()), "actionable": int((~d.ok_act).sum()),
                                     "any": int((~d.ok_all).sum())}}
        # top confusions
        conf = d[~d.ok_issue].groupby(["true_issue", "issue_type_id"]).size().sort_values(ascending=False).head(15)
        r["top_issue_confusions"] = [f"{a}->{b}: {n}" for (a, b), n in conf.items()]
        sevc = d[~d.ok_sev].groupby(["true_sev", "severity"]).size().sort_values(ascending=False)
        r["severity_confusions"] = [f"{a}->{b}: {n}" for (a, b), n in sevc.items()]
        actc = d[~d.ok_act].groupby(["true_act", "actionable"]).size()
        r["actionable_confusions"] = {f"{a}->{b}": int(n) for (a, b), n in actc.items()}
        # slices
        sl = {}
        for k, pat in PATTERNS.items():
            if k == "short_<=6_words":
                m = d.nw <= 6
            elif k == "praise_with_complaint_words":
                m = (d.true_issue == "NI01") & d.text.str.contains(r"not|nahi|illa|scan|stock|line|queue|late|expir|refund", case=False, regex=True)
            elif k == "store_missing":
                m = ~d.store_known.astype(bool)
            else:
                m = d.text.str.contains(pat, case=False, regex=True)
            sub = d[m]
            sl[k] = {"n": int(len(sub)), "issue_acc": round(float(sub.ok_issue.mean()), 3) if len(sub) else None,
                     "sev_acc": round(float(sub.ok_sev.mean()), 3) if len(sub) else None,
                     "act_acc": round(float(sub.ok_act.mean()), 3) if len(sub) else None,
                     "all3": round(float(sub.ok_all.mean()), 3) if len(sub) else None}
        r["slices"] = sl
        r["by_lang"] = d.groupby("lang")[["ok_issue", "ok_sev", "ok_act", "ok_all"]].mean().round(3).to_dict(orient="index")
        r["by_channel"] = d.groupby("channel")[["ok_issue", "ok_sev", "ok_act", "ok_all"]].mean().round(3).to_dict(orient="index")
        # critical cases
        crit = d[d.true_sev == "critical"]
        r["critical_cases"] = crit[["text", "true_issue", "issue_type_id", "severity"]].assign(text=crit.text.str[:160]).to_dict(orient="records")
        out[nm] = r
        d[~d.ok_all].to_csv(RESULTS / f"errors_{nm}.csv", index=False, encoding="utf-8")
    # where TF-IDF and hybrid disagree
    a = RESULTS / "val_predictions" / "DE_tfidf_directsev_decact_rules.csv"
    b = RESULTS / "val_predictions" / "DE_hybrid_directsev_decact_rules.csv"
    c = RESULTS / "val_predictions" / "DE_e5_lr_decomposed_rules.csv"
    if a.exists() and b.exists() and c.exists():
        A, B, C = pd.read_csv(a), pd.read_csv(b), pd.read_csv(c)
        dis = A[["feedback_id", "text", "lang", "true_issue", "true_sev", "true_act"]].copy()
        for nm, X in (("tfidf", A), ("hybrid", B), ("e5", C)):
            dis[f"{nm}_issue"], dis[f"{nm}_sev"], dis[f"{nm}_act"] = X.issue_type_id, X.severity, X.actionable
        dd = dis[(dis.tfidf_issue != dis.e5_issue) | (dis.tfidf_issue != dis.hybrid_issue)]
        out["tfidf_vs_e5_issue_disagreements"] = {
            "n": int(len(dd)), "tfidf_right": int((dd.tfidf_issue == dd.true_issue).sum()), "e5_right": int((dd.e5_issue == dd.true_issue).sum()),
            "hybrid_right": int((dd.hybrid_issue == dd.true_issue).sum()),
            "by_lang": dd.groupby("lang").apply(lambda g: {"n": len(g), "tfidf": int((g.tfidf_issue == g.true_issue).sum()),
                                                            "e5": int((g.e5_issue == g.true_issue).sum()),
                                                            "hybrid": int((g.hybrid_issue == g.true_issue).sum())}).to_dict()}
        dd.to_csv(RESULTS / "val_disagreements_tfidf_vs_e5.csv", index=False, encoding="utf-8")
    jdump(out, RESULTS / "error_analysis_data.json")
    for k, v in out.items():
        print("=" * 30, k)
        print({kk: vv for kk, vv in v.items() if kk not in ("critical_cases",)} if isinstance(v, dict) else v)


if __name__ == "__main__":
    main()
