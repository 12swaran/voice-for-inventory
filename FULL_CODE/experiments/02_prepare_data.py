"""Phase 2 - data preparation.

Merges feedback + labels, adds week index (from week_calendar, no hard-coded dates),
heuristic language, store resolution (original vs inferred), duplicate groups and
the chronological / rolling split assignments. Writes work/prepared.pkl and a store
resolution summary.

Run:  python FULL_CODE/experiments/02_prepare_data.py --data data --work work
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vos_classifier.features import add_basic_columns, norm_for_dedup  # noqa: E402
from vos_classifier.langid import detect_language  # noqa: E402
from vos_classifier.stores import StoreResolver  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--work", default="work")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    D, W, R = Path(a.data), Path(a.work), Path(a.results)
    W.mkdir(exist_ok=True, parents=True)
    R.mkdir(exist_ok=True, parents=True)

    fb = pd.read_csv(D / "feedback.csv", dtype={"store_id": str})
    lab = pd.read_csv(D / "feedback_labels_train.csv")
    sm = pd.read_csv(D / "store_master.csv")
    cal = pd.read_csv(D / "week_calendar.csv")

    df = fb.merge(lab, on="feedback_id", how="left")
    df["labelled"] = df.issue_type_id.notna()
    df = add_basic_columns(df, cal)
    df["lang"] = df.text.map(detect_language)
    df["norm"] = df.text.map(norm_for_dedup)
    df["dup_group"] = df.groupby("norm").ngroup()

    t0 = time.time()
    res = StoreResolver(sm).resolve(df)
    df = pd.concat([df, res], axis=1)
    t_store = time.time() - t0
    df["store_known"] = df.store_source.isin(["store_id", "text_exact", "text_fuzzy"])
    df["store_known_strict"] = df.store_source.isin(["store_id", "text_exact"])

    # consistency check: store_id present but text names a different locality
    r2 = StoreResolver(sm)
    conflicts = 0
    for sid, t in zip(df.store_id, df.text):
        if isinstance(sid, str):
            hits = r2._exact(str(t).lower())
            if hits and sid.upper() not in hits:
                conflicts += 1

    # chronological split (weeks 1-10 train / 11-13 validation) and rolling folds
    df["split"] = "unlabelled"
    df.loc[df.labelled & (df.week <= 10), "split"] = "train"
    df.loc[df.labelled & (df.week >= 11) & (df.week <= 13), "split"] = "val"

    summary = dict(
        n_rows=int(len(df)), n_labelled=int(df.labelled.sum()),
        split_counts=df.split.value_counts().astype(int).to_dict(),
        store_source_all=df.store_source.value_counts().astype(int).to_dict(),
        store_source_labelled=df[df.labelled].store_source.value_counts().astype(int).to_dict(),
        store_source_by_channel=pd.crosstab(df.channel, df.store_source).astype(int).to_dict(orient="index"),
        fuzzy_examples=df[df.store_source == "text_fuzzy"][["text", "store_matched_text"]].head(15).values.tolist(),
        ambiguous_examples=df[df.store_source == "ambiguous"][["text", "store_matched_text"]].head(10).values.tolist(),
        store_id_vs_text_conflicts=int(conflicts),
        store_resolution_seconds=round(t_store, 2),
        val_rows_exact_norm_dup_of_train=int(df[df.split == "val"].norm.isin(set(df[df.split == "train"].norm)).sum()),
        lang_by_split=pd.crosstab(df.split, df.lang).astype(int).to_dict(orient="index"),
    )
    # actionable vs store_known on labelled store-dependent issues
    L = df[df.labelled].copy()
    store_dep = L.issue_type_id.str.startswith("IT") & ~L.issue_type_id.isin([f"IT{i}" for i in range(23, 30)])
    summary["actionable_rate_store_dependent_by_store_source"] = L[store_dep].groupby("store_source").actionable.agg(["mean", "size"]).round(3).to_dict(orient="index")
    summary["actionable_rate_IT23_29_by_store_source"] = L[L.issue_type_id.isin([f"IT{i}" for i in range(23, 30)])].groupby("store_source").actionable.agg(["mean", "size"]).round(3).to_dict(orient="index")

    df.to_pickle(W / "prepared.pkl")
    (R / "store_resolution_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
