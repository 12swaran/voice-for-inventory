"""Phase 1 - dataset inspection. Writes results/data_report.json (narrative summary: DATA_REPORT.md).

Run:  python FULL_CODE/experiments/01_inspect_data.py --data data
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vos_classifier.langid import detect_language  # noqa: E402


def norm_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"[^\w\s]", " ", t)          # strip punctuation / emoji for near-dup detection only
    t = re.sub(r"\d+", "0", t)
    return re.sub(r"\s+", " ", t).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    D, O = Path(a.data), Path(a.out)
    O.mkdir(exist_ok=True, parents=True)

    fb = pd.read_csv(D / "feedback.csv", dtype={"store_id": str})
    lab = pd.read_csv(D / "feedback_labels_train.csv")
    tax = pd.read_csv(D / "issue_taxonomy.csv")
    sm = pd.read_csv(D / "store_master.csv")
    cal = pd.read_csv(D / "week_calendar.csv")
    inc = pd.read_csv(D / "emerging_incidents_train.csv")

    R: dict = {}
    R["files"] = {n: dict(rows=int(len(df)), cols=list(df.columns), dtypes={c: str(t) for c, t in df.dtypes.items()})
                  for n, df in [("feedback", fb), ("labels", lab), ("taxonomy", tax), ("stores", sm), ("calendar", cal), ("incidents", inc)]}
    R["missing_feedback"] = {c: int(fb[c].isna().sum()) for c in fb.columns}
    R["missing_labels"] = {c: int(lab[c].isna().sum()) for c in lab.columns}
    R["dup_feedback_ids"] = int(fb.feedback_id.duplicated().sum())
    R["dup_label_ids"] = int(lab.feedback_id.duplicated().sum())

    # weeks
    start = pd.Timestamp(cal.week_start.min())
    fb["created_at"] = pd.to_datetime(fb.created_at)
    fb["week"] = (fb.created_at.dt.normalize() - start).dt.days // 7 + 1
    R["records_per_week"] = {int(k): int(v) for k, v in fb.week.value_counts().sort_index().items()}
    R["records_weeks_1_13"] = int((fb.week <= 13).sum())
    R["records_weeks_14_26"] = int((fb.week >= 14).sum())

    # label join
    m = lab.merge(fb, on="feedback_id", how="left", indicator=True)
    R["labels_matched"] = int((m._merge == "both").sum())
    R["labels_unmatched"] = int((m._merge != "both").sum())
    R["label_weeks"] = {int(k): int(v) for k, v in m.week.value_counts().sort_index().items()}
    R["labels_outside_weeks_1_13"] = int((m.week > 13).sum())
    R["invalid_issue_ids"] = int((~lab.issue_type_id.isin(tax.issue_type_id)).sum())

    # label distributions
    R["issue_dist"] = lab.issue_type_id.value_counts().sort_index().astype(int).to_dict()
    R["issue_min_count"] = int(lab.issue_type_id.value_counts().min())
    R["issue_max_count"] = int(lab.issue_type_id.value_counts().max())
    R["severity_dist"] = lab.severity.value_counts().astype(int).to_dict()
    R["actionable_dist"] = {str(k): int(v) for k, v in lab.actionable.value_counts().items()}
    R["severity_by_issue"] = pd.crosstab(lab.issue_type_id, lab.severity).astype(int).to_dict(orient="index")
    R["actionable_rate_by_issue"] = lab.groupby("issue_type_id").actionable.mean().round(3).to_dict()

    # policy floor consistency in the labels
    floor = dict(zip(tax.issue_type_id, tax.policy_severity_floor))
    order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    below = lab[lab.severity.map(order) < lab.issue_type_id.map(floor).map(order)]
    R["labels_below_policy_floor"] = int(len(below))
    ni_act = lab[lab.issue_type_id.str.startswith("NI") & (lab.actionable == 1)]
    R["non_issue_labelled_actionable"] = int(len(ni_act))
    R["non_issue_severity"] = lab[lab.issue_type_id.str.startswith("NI")].severity.value_counts().astype(int).to_dict()

    # actionable vs store availability among IT01-IT22/IT30 (store-dependent)
    m["has_store_id"] = m.store_id.notna()
    store_dep = m[m.issue_type_id.str.startswith("IT") & ~m.issue_type_id.isin([f"IT{i}" for i in range(23, 30)])]
    R["store_dependent_actionable_by_store_id_present"] = store_dep.groupby("has_store_id").actionable.mean().round(3).to_dict()
    nostore = m[m.issue_type_id.isin([f"IT{i}" for i in range(23, 30)])]
    R["IT23_29_actionable_by_store_id_present"] = nostore.groupby("has_store_id").actionable.mean().round(3).to_dict()

    # channels
    R["channel_dist_all"] = fb.channel.value_counts().astype(int).to_dict()
    R["channel_dist_labelled"] = m.channel.value_counts().astype(int).to_dict()
    R["store_id_present_by_channel"] = fb.groupby("channel").store_id.apply(lambda s: round(s.notna().mean(), 3)).to_dict()
    R["rating_present_by_channel"] = fb.groupby("channel").rating.apply(lambda s: round(s.notna().mean(), 3)).to_dict()
    R["rating_dist"] = {str(k): int(v) for k, v in fb.rating.value_counts(dropna=False).sort_index().items()}
    R["issue_by_channel_labelled"] = pd.crosstab(m.issue_type_id, m.channel).astype(int).to_dict(orient="index")
    R["store_ids_valid"] = int(fb.store_id.dropna().isin(sm.store_id).mean() * 1e4) / 1e4
    R["n_distinct_store_ids"] = int(fb.store_id.nunique())

    # text lengths
    L = fb.text.fillna("").str.len()
    W = fb.text.fillna("").str.split().str.len()
    R["text_len_chars"] = {k: float(v) for k, v in L.describe(percentiles=[.05, .25, .5, .75, .95]).round(1).items()}
    R["text_len_words"] = {k: float(v) for k, v in W.describe(percentiles=[.05, .25, .5, .75, .95]).round(1).items()}
    R["text_len_by_channel_median"] = fb.assign(L=L).groupby("channel").L.median().to_dict()
    R["very_short_texts_le_15_chars"] = int((L <= 15).sum())
    R["empty_texts"] = int((fb.text.fillna("").str.strip() == "").sum())
    R["texts_with_inaudible"] = int(fb.text.str.contains(r"\[inaudible\]", na=False).sum())
    emoji = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    R["texts_with_emoji"] = int(fb.text.fillna("").map(lambda t: bool(emoji.search(t))).sum())

    # duplicates
    fb["norm"] = fb.text.fillna("").map(norm_text)
    R["exact_dup_texts_rows"] = int(fb.text.duplicated(keep=False).sum())
    R["distinct_texts"] = int(fb.text.nunique())
    R["distinct_norm_texts"] = int(fb.norm.nunique())
    R["norm_dup_rows"] = int(fb.norm.duplicated(keep=False).sum())
    top = fb.text.value_counts().head(10)
    R["top_repeated_texts"] = {k: int(v) for k, v in top.items()}
    m["norm"] = m.text.fillna("").map(norm_text)
    R["labelled_distinct_norm_texts"] = int(m.norm.nunique())
    # do identical texts carry identical labels?
    g = m.groupby("norm").agg(n=("issue_type_id", "size"), ni=("issue_type_id", "nunique"), ns=("severity", "nunique"), na=("actionable", "nunique"))
    g = g[g.n > 1]
    R["labelled_norm_groups_with_repeats"] = int(len(g))
    R["labelled_norm_groups_conflicting_issue"] = int((g.ni > 1).sum())
    R["labelled_norm_groups_conflicting_severity"] = int((g.ns > 1).sum())
    R["labelled_norm_groups_conflicting_actionable"] = int((g.na > 1).sum())

    # train(1-10) vs val(11-13) overlap in normalised text
    tr, va = m[m.week <= 10], m[m.week >= 11]
    R["split_sizes_w1_10_vs_w11_13"] = [int(len(tr)), int(len(va))]
    R["val_rows_with_norm_text_seen_in_train"] = int(va.norm.isin(set(tr.norm)).sum())
    # labelled texts that also appear in weeks 14-26 unlabelled
    test_norm = set(fb.loc[fb.week >= 14, "norm"])
    R["test_rows_norm_text_seen_in_labelled"] = int(fb.loc[fb.week >= 14, "norm"].isin(set(m.norm)).sum())
    R["test_rows_total"] = int((fb.week >= 14).sum())
    _ = test_norm

    # language heuristic
    fb["lang"] = fb.text.fillna("").map(detect_language)
    m["lang"] = m.text.fillna("").map(detect_language)
    R["lang_heuristic_all"] = fb.lang.value_counts().astype(int).to_dict()
    R["lang_heuristic_labelled"] = m.lang.value_counts().astype(int).to_dict()
    R["lang_by_channel"] = pd.crosstab(fb.channel, fb.lang).astype(int).to_dict(orient="index")
    R["code_mixed_examples"] = fb.groupby("lang").text.apply(lambda s: s.sample(3, random_state=0).tolist()).to_dict()

    # store locality mentions in text
    loc = {r.store_id: r.store_name.split(" ", 2)[2].lower() for r in sm.itertuples()}
    low = fb.text.fillna("").str.lower()
    hits = np.zeros(len(fb), int)
    for s, l in loc.items():
        hits += low.str.contains(re.escape(l), regex=True).to_numpy()
    R["rows_store_id_missing"] = int(fb.store_id.isna().sum())
    R["rows_store_missing_but_locality_in_text"] = int(((hits > 0) & fb.store_id.isna()).sum())
    R["rows_store_missing_multi_locality"] = int(((hits > 1) & fb.store_id.isna()).sum())
    R["localities"] = sorted(loc.values())
    R["duplicate_localities"] = [k for k, v in Counter(loc.values()).items() if v > 1]
    R["stores_by_region_format"] = pd.crosstab(sm.region, sm.format).astype(int).to_dict(orient="index")
    R["incident_example"] = inc.to_dict(orient="records")

    (O / "data_report.json").write_text(json.dumps(R, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in R.items() if k not in ("severity_by_issue", "issue_by_channel_labelled", "code_mixed_examples",
                                                             "localities", "lang_by_channel", "files")}, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
