import pandas as pd
from voice.replay import series


def test_replay_limits_weeks_and_regions_and_preserves_missing_weeks():
    data = pd.DataFrame(dict(week_start=pd.to_datetime(["2026-05-04"]*3+["2026-05-18"]),
                             store_id_resolved=["A","A","B","C"], region=["East","East","West","North"],
                             severity=["critical","low","high","high"], actionable=[1,1,0,1]))
    flags = pd.DataFrame(dict(store_id=["A","C"], as_of_week_start=["2026-05-04","2026-05-18"],
                              region=["East","North"], store_name=["One","Two"], issue_type="Checkout",
                              owner_function="Ops", observed=2, expected=0.3))
    tracks = series(data, flags, "2026-05-11", "All regions")
    assert [t["name"] for t in tracks] == ["All regions","East","West","One · A"]
    assert tracks[0]["points"][0][1:3] == [3,1]
    assert tracks[1]["points"][0][1:3] == [2,1]
    assert tracks[2]["points"][0][3] == []
    assert tracks[3]["points"][1] == ["11 May",0,0,[]]


def test_store_replay_counts_only_the_issue_and_keeps_regional_alerts():
    from voice.replay import replay_data
    data = pd.DataFrame(dict(
        week_start=pd.to_datetime(["2026-05-04"]*3+["2026-05-18"]),
        store_id_resolved=["A","A","B","C"], region=["East","East","East","North"],
        store_name=["One","One","Two","Three"], city="Patna", issue_type_id=["IT17","IT01","IT17","IT17"],
        issue_type=["Contamination","Queue","Contamination","Contamination"], owner_function="Merchandising",
        severity="high", is_operational=True, feedback_id=["f1","f2","f3","f4"], text="Complaint", channel="in_app"))
    flags = pd.DataFrame(dict(store_id=["A","B","C"], as_of_week_start=["2026-05-04","2026-05-04","2026-05-18"],
                              issue_type_id="IT17", observed=[5,3,20], expected=0.3))
    payload = replay_data(data, flags, "2026-05-11", "A")
    assert payload["dates"] == ["04 May 2026","11 May 2026"]
    assert all(s["store"] == "A" for s in payload["stories"])
    first = payload["groups"][0]
    assert {r["feedback_id"] for r in first["rows"]} == {"f1","f3"}
    assert {e["store"] for e in first["events"]} == {"A","B"}
    assert replay_data(data, flags, "2026-04-20") is None
    quiet = replay_data(data, flags.iloc[:0], "2026-05-04")
    assert quiet["groups"][0]["events"] == []


def test_replay_escapes_dataset_content(monkeypatch):
    import voice.replay as replay
    import streamlit as st
    rendered = []
    monkeypatch.setattr(replay, "replay_data", lambda *args: {"unsafe":"</script><script>bad()"})
    monkeypatch.setattr(replay, "render_rates", lambda *args: None)
    monkeypatch.setattr(st, "iframe", lambda html, **kw: rendered.append(html))
    replay.render_replay(pd.DataFrame(), pd.DataFrame(), "2026-05-11", "East")
    assert "</script><script>bad()" not in rendered[0]
    assert r"\u003c/script>" in rendered[0]
