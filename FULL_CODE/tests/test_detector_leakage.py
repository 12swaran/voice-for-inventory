"""Phase 13 future-data leakage tests for the emerging-issue detector.

Run:  python FULL_CODE/tests/test_detector_leakage.py [--quick]
(pytest-compatible function names; pytest is not required.)

1. classifier row-independence: predictions for weeks <= t are identical whether or not later rows are present
2. cube-level causality: for EVERY week t, flags computed from data truncated at t's Sunday == week-t flags of a run that
   has all 26 weeks (so no statistic, threshold or suppression state looks ahead)
3. adding a huge synthetic future spike does not change any earlier week's flags
4. the CLI path (run_week) truncates at the Sunday: a feedback file with extra future rows gives identical flags
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FULL_CODE = HERE.parent
ROOT = FULL_CODE.parent
sys.path.insert(0, str(FULL_CODE))

from emerging.config import FINAL_CONFIG  # noqa: E402
from emerging.cube import build_cube  # noqa: E402
from emerging.data import calendar_start, enrich, load_refs  # noqa: E402
from emerging.engine import detect_from_predictions, load_classifier, run_week  # noqa: E402
from emerging.registry import run_config  # noqa: E402

DATA = ROOT / "data"
_STATE = {}


def _setup():
    if not _STATE:
        refs = load_refs(DATA)
        fb = pd.read_csv(DATA / "feedback.csv", dtype={"store_id": str})
        pipe, _ = load_classifier(DATA)
        pred = pipe.classify(fb, DATA)
        _STATE.update(refs=refs, fb=fb, pipe=pipe, pred=pred, start=calendar_start(refs))
    return _STATE


def _cut(fb, start, w):
    return fb[pd.to_datetime(fb["created_at"]) < start + pd.Timedelta(weeks=w + 1)].reset_index(drop=True)


def test_classifier_row_independence(weeks=(4, 12, 20)):
    st = _setup()
    for w in weeks:
        sub = _cut(st["fb"], st["start"], w)
        p_sub = st["pipe"].classify(sub, DATA).set_index("feedback_id")
        p_all = st["pred"].set_index("feedback_id").loc[p_sub.index]
        for c in ("issue_type_id", "severity", "actionable", "store_id_inferred", "store_evidence_ok"):
            a, b = p_sub[c].astype(object).fillna("<NA>").astype(str).to_numpy(), p_all[c].astype(object).fillna("<NA>").astype(str).to_numpy()  # pandas 3: astype(str) keeps NaN, and NaN != NaN
            assert (a == b).all(), f"week {w}: column {c} differs for {(a != b).sum()} rows"
        assert np.allclose(p_sub["issue_margin"], p_all["issue_margin"]), f"week {w}: margins differ"
    print(f"ok  classifier predictions of earlier rows unchanged by later rows (weeks {weeks})")


def _week_flags(fb, pred, refs, w, start):
    return detect_from_predictions(fb, pred, refs, start + pd.Timedelta(weeks=w), FINAL_CONFIG).reset_index(drop=True)


def test_every_week_causal():
    st = _setup()
    fb, pred, refs, start = st["fb"], st["pred"], st["refs"], st["start"]
    m = enrich(fb, pred, refs)
    W = int(m["week_index"].max())
    full_sel, _ = run_config(build_cube(m, refs, W), FINAL_CONFIG)
    for w in range(W):
        sub = _cut(fb, start, w)
        psub = pred[pred["feedback_id"].isin(sub["feedback_id"])]
        msub = enrich(sub, psub, refs)
        sel, _ = run_config(build_cube(msub, refs, w + 1), FINAL_CONFIG)
        a = sel[sel["w"] == w][["s", "i"]].to_numpy().tolist()
        b = full_sel[full_sel["w"] == w][["s", "i"]].to_numpy().tolist()
        assert a == b, f"week {w + 1}: truncated {a} vs full-data {b}"
    print(f"ok  all {W} weeks: flags from data truncated at the week's Sunday == flags inside a full-data run")


def test_future_spike_does_not_change_past(split_week=12):
    st = _setup()
    fb, pred, refs, start = st["fb"], st["pred"], st["refs"], st["start"]
    m = enrich(fb, pred, refs)
    W = int(m["week_index"].max())
    base, _ = run_config(build_cube(m, refs, W), FINAL_CONFIG)
    # inject 40 fake future complaints at every store for one issue in the week after split_week
    later = m[m["week_index"] == split_week + 2].head(1)
    fake = []
    for k, s in enumerate(refs["store_master"]["store_id"]):
        for j in range(40):
            r = later.iloc[0].copy()
            r["feedback_id"] = f"FUTURE-{k:03d}-{j:03d}"
            r["store_id_original"] = s
            r["store_id_resolved"] = s
            r["evidence_ok"] = True
            r["issue_type_id"] = "IT10"
            fake.append(r)
    m2 = pd.concat([m, pd.DataFrame(fake)], ignore_index=True)
    alt, _ = run_config(build_cube(m2, refs, W), FINAL_CONFIG)
    a = base[base["w"] <= split_week][["w", "s", "i"]].to_numpy().tolist()
    b = alt[alt["w"] <= split_week][["w", "s", "i"]].to_numpy().tolist()
    assert a == b, "a future spike changed earlier weeks' flags"
    assert not alt[alt["w"] == split_week + 1].equals(base[base["w"] == split_week + 1]), "sanity: the spike week should change"
    print(f"ok  a 2,400-record future spike in week {split_week + 2} leaves weeks 1-{split_week + 1} unchanged")


def test_cli_truncates_future_rows(week=8):
    st = _setup()
    start = st["start"]
    monday = (start + pd.Timedelta(weeks=week - 1)).strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for f in ("store_master.csv", "issue_taxonomy.csv", "week_calendar.csv", "feedback_labels_train.csv"):
            (td / f).write_bytes((DATA / f).read_bytes())
        _cut(st["fb"], start, week - 1).to_csv(td / "feedback.csv", index=False)
        f_trunc, _ = run_week(td / "feedback.csv", monday)
    f_full, _ = run_week(DATA / "feedback.csv", monday)
    pd.testing.assert_frame_equal(f_trunc.reset_index(drop=True), f_full.reset_index(drop=True))
    print(f"ok  CLI path: week {week} flags identical with a truncated file and with the full file ({len(f_full)} flags)")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    test_classifier_row_independence((4, 12) if quick else (4, 12, 20))
    test_every_week_causal()
    test_future_spike_does_not_change_past()
    test_cli_truncates_future_rows()
    print("ALL LEAKAGE TESTS PASSED")
