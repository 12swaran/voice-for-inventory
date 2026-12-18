"""Joining reports of one problem into an incident (fault F8)."""
import pandas as pd

from conftest import FULL_CODE, ROOT
from voice.incidents import assign_incidents, incident_table


def frame(*rows):
    cols = ["feedback_id", "store_id_resolved", "issue_type_id", "created_at", "channel"]
    d = pd.DataFrame(rows, columns=cols)
    return d.assign(created_at=pd.to_datetime(d["created_at"]), is_operational=d["issue_type_id"].str.startswith("IT"), text="the freezer is off",
                    store_name="S", region="East", issue_type="Cold chain", owner_function="Store Ops", severity="high", actionable=1, issue_margin=1.0)


def test_three_channels_within_three_days_are_one_incident():
    d = frame(("a", "S1", "IT10", "2026-05-01 09:00", "in_app"), ("b", "S1", "IT10", "2026-05-02 09:00", "staff_shift_note"), ("c", "S1", "IT10", "2026-05-03 18:00", "call_centre_ticket"))
    t = incident_table(d.assign(incident_id=assign_incidents(d)))
    assert len(t) == 1 and t.reports[0] == 3 and t.channels[0] == 3 and t.feedback_ids[0] == "a;b;c"


def test_different_stores_issues_and_distant_days_stay_apart():
    d = frame(("a", "S1", "IT10", "2026-05-01", "in_app"), ("b", "S2", "IT10", "2026-05-01", "in_app"), ("c", "S1", "IT06", "2026-05-01", "in_app"),
              ("d", "S1", "IT10", "2026-05-11", "in_app"), ("e", None, "IT23", "2026-05-01", "in_app"), ("f", None, "IT23", "2026-05-01", "in_app"), ("g", "S1", "NI01", "2026-05-01", "in_app"))
    ids = assign_incidents(d)
    assert ids.iloc[:6].nunique() == 6 and ids.iloc[6] == ""


def test_daily_reports_do_not_chain_into_one_long_incident():
    d = frame(*((f"r{i:02d}", "S1", "IT10", f"2026-05-{i + 1:02d}", "in_app") for i in range(28)))
    d["incident_id"] = assign_incidents(d)
    span = d.groupby("incident_id")["created_at"].agg(lambda s: (s.max() - s.min()).days)
    assert span.max() <= 7 and 1 < len(span) < 28
    again = d.sample(frac=1, random_state=1)
    assert assign_incidents(again).sort_index().equals(d["incident_id"])


def test_dataset_incidents_keep_every_record_and_leave_predictions_alone():
    m = pd.read_csv(FULL_CODE / "artifacts" / "feedback_enriched.csv", low_memory=False)
    t = pd.read_csv(FULL_CODE / "artifacts" / "incidents.csv")
    op = m[m["is_operational"]]
    assert t["reports"].sum() == len(op) and op["incident_id"].notna().all() and t["incident_id"].is_unique and len(t) < len(op)
    assert op.groupby("incident_id")["issue_type_id"].nunique().max() == 1 and op.groupby("incident_id")["store_id_resolved"].nunique().max() <= 1
    p = pd.read_csv(ROOT / "submission" / "R5_predictions.csv")
    cols = ["feedback_id", "issue_type_id", "severity", "actionable"]
    assert p[cols].sort_values("feedback_id").reset_index(drop=True).equals(m[cols].sort_values("feedback_id").reset_index(drop=True))
