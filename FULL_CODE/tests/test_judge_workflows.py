"""Regressions for the weekly briefing, cross-week search and official command."""
from datetime import date
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from voice import lab
from voice.briefing import _history

ROOT = Path(__file__).resolve().parents[1]


def workspace(name):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_page").set_value(name).run()
    assert not app.exception
    return app


def inbox(app):
    """The messages the inbox list shows on its current page: reference, store and urgency of each."""
    html = "".join(h.value for h in app.get("html") if 'class="k-inbox"' in h.value)
    items = html.split('<details class="k-ib ')[1:]
    return pd.DataFrame({
        "Reference": [re.search(r"Reference <code>([^<]+)</code>", i).group(1) for i in items],
        "Store": [re.search(r'k-ib-store">([^<]+)<', i).group(1) for i in items],
        "How urgent": [re.search(r'class="k-badge k-[a-z]+">([^<]+)<', i).group(1) for i in items],
    })


def inbox_total(app):
    """The message count in the line above the inbox ("**12 messages**, ...")."""
    return next(int(m.group(1).replace(",", "")) for x in app.markdown
                if (m := re.match(r"\*\*([\d,]+) messages?\*\*", str(x.value))))


def test_historical_feedback_can_be_found_filtered_and_reset():
    app = workspace("Explore")
    app.radio(key="exp_view").set_value("Search feedback").run()
    assert app.radio(key="exp_scope_mode").value == "All weeks"
    app.text_input(key="exp_search").set_value("fb-3vuo4det").run()
    assert inbox(app)["Reference"].tolist() == ["FB-3VUO4DET"]
    app.radio(key="exp_scope_mode").set_value("Selected reporting week").run()
    assert any("No matches" in item.value for item in app.info)
    app.radio(key="exp_scope_mode").set_value("Custom date range").run()
    assert inbox(app)["Reference"].tolist() == ["FB-3VUO4DET"]
    app.date_input(key="exp_custom_dates").set_value((date(2026, 5, 18), date(2026, 5, 24))).run()
    assert any("No matches" in item.value for item in app.info)
    app.button(key="exp_reset").click().run()
    assert app.text_input(key="exp_search").value == ""
    assert app.radio(key="exp_scope_mode").value == "All weeks"
    app.text_input(key="exp_search").set_value("ST-D69EG").run()
    assert set(inbox(app).Store) == {"Saffron Market Kankarbagh"}
    assert not app.exception


def test_regional_brief_and_linked_search_share_scope():
    app = workspace("Weekly reports")
    app.selectbox(key="reg_brief_picker").set_value("East").run()
    data = pd.read_csv(ROOT / "artifacts/feedback_enriched.csv", usecols=["region", "week_start", "severity"])
    east = data[data.region.eq("East") & data.week_start.eq(data.week_start.max())]
    assert {m.label: m.value for m in app.metric}["Feedback"] == f"{len(east):,}"
    app.button(key="brief_critical").click().run()
    assert not app.exception
    assert app.selectbox(key="region_filter").value == "East"
    assert app.radio(key="exp_scope_mode").value == "Selected reporting week"
    assert inbox_total(app) == east.severity.eq("critical").sum()
    assert set(inbox(app)["How urgent"]) == {"Fix today"}


def test_history_distinguishes_missing_feedback_and_zero_mentions():
    days = pd.date_range("2026-05-04", periods=4, freq="7D")
    data = pd.DataFrame({"week_start": days[[0, 2, 3]], "issue_type_id": ["A", "B", "A"], "is_operational": True})
    assert [n for _, n in _history(data, days[2], "A")][-3:] == [1, None, 0]


@pytest.mark.parametrize("output", [None, "", "wrong,header\n", ",".join(lab.FLAG_FIELDS) + "\n2026-05-04,S,I,0.8,A;B\n"])
def test_invalid_detector_file_is_not_a_quiet_week(tmp_path, monkeypatch, output):
    (tmp_path / "feedback.csv").touch()

    def fake_run(cmd, **kwargs):
        if output is not None:
            Path(cmd[-1]).write_text(output)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(lab.subprocess, "run", fake_run)
    run = lab.run_detector(tmp_path, "2026-05-13")
    assert not run["ok"] and not run["csv"] and "Could not read" in run["log"]


def test_run_only_belongs_to_selected_date(monkeypatch):
    app = workspace("Evaluation lab")
    monkeypatch.setattr(lab, "run_detector", lambda *args: {
        "ok": True, "command": "demo", "flags": pd.DataFrame(columns=lab.FLAG_FIELDS),
        "seconds": 1, "csv": ",".join(lab.FLAG_FIELDS), "log": ""})
    app.button(key="lab_run_btn").click().run()
    assert any("Run complete" in item.value for item in app.info)
    app.button(key="lab_example").click().run()
    assert app.date_input[0].value == date(2026, 5, 11)
    assert not app.exception and not app.success and "lab_run" not in app.session_state


def test_comparison_accepts_row_order_and_numeric_format_only():
    rows = [["2026-05-11", "X", "A", 1, "a;b"], ["2026-05-11", "Y", "B", 0, "c;d"]]
    saved = pd.DataFrame(rows, columns=lab.FLAG_FIELDS)
    live = saved.iloc[::-1].astype({"confidence": float})
    assert lab.same_flags(saved, live)
    live.loc[0, "evidence_feedback_ids"] = "e;f"
    assert not lab.same_flags(saved, live)
