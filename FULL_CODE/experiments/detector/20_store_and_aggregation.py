"""Phases 1-3: master dataset, store identification evaluation, weekly aggregation summary.

Outputs (results/detector/): store_identification_report.json, store_identification_examples.csv,
aggregation_summary.json; work/detector/master_dataset.csv.gz, weekly_issue_aggregates.csv.gz, weekly_store_volume.csv.gz
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from _common import DATA, RESULTS, WORK, dump, master_and_cube
from vos_classifier.stores import StoreResolver

refs, fb, pred, m, cube = master_and_cube()
sm = refs["store_master"]

# ---------------------------------------------------------------- Phase 1: master dataset
cols = ["feedback_id", "channel", "created_at", "store_id_original", "store_id_resolved", "store_method", "store_confidence",
        "evidence_ok", "issue_type_id", "issue_type", "owner_function", "policy_floor", "is_actionable_category", "severity",
        "actionable", "issue_margin", "lang", "store_name", "region", "city", "format", "size_sqft", "avg_weekly_footfall",
        "week_index", "week_start", "week_end", "rating", "text"]
m[cols].to_csv(WORK / "master_dataset.csv.gz", index=False)

# ---------------------------------------------------------------- Phase 2: store identification
rep = {}
rep["coverage_by_method"] = m["store_method"].value_counts().to_dict()
rep["coverage_by_channel"] = pd.crosstab(m["channel"], m["store_method"]).to_dict(orient="index")
rep["evidence_eligible_share"] = round(float(m["evidence_ok"].mean()), 4)
rep["missing_original_store_id"] = int(m["store_id_original"].isna().sum())
miss = m[m["store_id_original"].isna()]
rep["of_missing_ids_resolved_exact"] = round(float((miss["store_method"] == "text_exact").mean()), 4)
rep["of_missing_ids_fuzzy"] = int((miss["store_method"] == "text_fuzzy").sum())
rep["of_missing_ids_ambiguous"] = int((miss["store_method"] == "ambiguous").sum())

# Accuracy check: rows that HAVE a store_id and whose text also names a locality -> resolve from text alone and compare.
res = StoreResolver(sm)
has = m[m["store_id_original"].notna()].copy()
loc_rx = re.compile("|".join(re.escape(x.lower()) for x in sorted(sm["locality"], key=len, reverse=True)))
has = has[has["text"].str.lower().str.contains(loc_rx)]
tr = [res.resolve_one(None, t, use_fuzzy=False) for t in has["text"]]
has["text_store"] = [x.store_id_inferred for x in tr]
has["text_src"] = [x.source for x in tr]
resolved = has[has["text_store"].notna()]
rep["text_resolution_check"] = {
    "rows_with_store_id_and_locality_in_text": int(len(has)),
    "resolved_exact_from_text_alone": int(len(resolved)),
    "agree_with_store_id": round(float((resolved["text_store"] == resolved["store_id_original"]).mean()), 4) if len(resolved) else None,
    "ambiguous_from_text_alone": int((has["text_src"] == "ambiguous").sum()),
}
wrong = resolved[resolved["text_store"] != resolved["store_id_original"]]

# Agreement with the official evidence rule (evaluate.py: empty store_id + locality substring in lower-cased text)
loc = {r.store_id: r.store_name.split(" ", 2)[2].lower() for r in sm.itertuples()}
nost = m[m["store_id_original"].isna()]
txt = nost["text"].str.lower()
official_any = np.zeros(len(nost), bool)
n_official_stores = np.zeros(len(nost), int)
for sid, l in loc.items():
    hit = txt.str.contains(l, regex=False).to_numpy()
    official_any |= hit
    n_official_stores += hit
ours = nost["evidence_ok"].to_numpy()
ok_ours = nost[ours]
official_match_ours = [loc[s] in t for s, t in zip(ok_ours["store_id_resolved"], ok_ours["text"].str.lower())]
rep["official_rule_agreement"] = {
    "rows_without_store_id": int(len(nost)),
    "official_rule_accepts_some_store": int(official_any.sum()),
    "official_rule_accepts_2plus_stores": int((n_official_stores >= 2).sum()),
    "ours_evidence_eligible": int(ours.sum()),
    "ours_eligible_and_official_accepts_our_store": int(np.sum(official_match_ours)),
    "official_accepts_but_ours_not_eligible": int((official_any & ~ours).sum()),
}
ex = pd.concat([
    nost[(n_official_stores >= 2)].assign(case="official_rule_matches_2plus_localities").head(15),
    nost[official_any & ~ours].assign(case="official_accepts_but_ours_not").head(15),
    m[m["store_method"] == "text_fuzzy"].assign(case="fuzzy_only_not_evidence"),
    wrong.assign(case="text_locality_disagrees_with_store_id").head(15),
])[["case", "feedback_id", "store_id_original", "store_id_resolved", "store_method", "text"]]
ex.to_csv(RESULTS / "store_identification_examples.csv", index=False)
dump(rep, "store_identification_report.json")

# ---------------------------------------------------------------- Phase 3: aggregation tables
S, I, W = cube.C.shape
idx = pd.MultiIndex.from_product([cube.stores, cube.issues, [d.strftime("%Y-%m-%d") for d in cube.week_starts]],
                                 names=["store_id", "issue_type_id", "week_start"])
ev = cube.ev.copy()
ev["key"] = list(zip(ev.s, ev.i, ev.w))
ids = ev.sort_values("issue_margin", ascending=False).groupby(["s", "i", "w"])["feedback_id"].apply(lambda x: ";".join(x))
agg = pd.DataFrame({"complaints": cube.C.ravel(), "actionable": cube.A.ravel(), "high_or_critical": cube.H.ravel(),
                    "critical": cube.K.ravel(), "distinct_channels": cube.NCH.ravel(), "distinct_days": cube.DAYS.ravel()}, index=idx)
agg["store_week_feedback"] = np.repeat(cube.V[:, None, :], I, axis=1).ravel()
agg["exposure_observed"] = agg["store_week_feedback"] > 0
sup = pd.Series({(cube.stores[s], cube.issues[i], cube.week_starts[w].strftime("%Y-%m-%d")): v for (s, i, w), v in ids.items()})
agg["supporting_feedback_ids"] = sup.reindex(agg.index).fillna("").to_numpy()
agg.reset_index().to_csv(WORK / "weekly_issue_aggregates.csv.gz", index=False)
vol = pd.DataFrame(cube.V, index=cube.stores, columns=[d.strftime("%Y-%m-%d") for d in cube.week_starts])
vol.to_csv(WORK / "weekly_store_volume.csv.gz")

# actionable vs all, how much evidence each keeps; exposure-missing weeks
summ = {
    "cells": int(S * I * W), "nonzero_cells": int((cube.C > 0).sum()),
    "operational_eligible_records": int(cube.C.sum()), "of_which_actionable": int(cube.A.sum()),
    "high_or_critical": int(cube.H.sum()), "critical": int(cube.K.sum()),
    "store_weeks_without_any_feedback": int((cube.V == 0).sum()),
    "cells_count_ge2_per_week_mean": float((cube.C >= 2).sum((0, 1)).mean()),
    "cells_count_ge3_per_week_mean": float((cube.C >= 3).sum((0, 1)).mean()),
    "high_critical_records_marked_non_actionable": int((cube.H - np.minimum(cube.H, cube.A)).clip(0).sum()),
    "store_volume_per_week_by_format": pd.Series(cube.V.mean(1), index=cube.formats).groupby(level=0).mean().round(2).to_dict(),
    "corr_store_volume_vs_footfall": round(float(np.corrcoef(cube.V.mean(1), cube.footfall)[0, 1]), 4),
}
dump(summ, "aggregation_summary.json")
print(rep)
print(summ)
