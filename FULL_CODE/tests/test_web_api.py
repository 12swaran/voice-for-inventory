"""The website's JSON API (api/dashboard.py and api/workspace.py) with the network blocked and Ghost Manager offline."""
import io
import socket
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import workspace
from api.main import app
from voice import ghost_jobs

WEEK = "2026-05-18"          # a week with one warning
URGENCY = {"Fix today", "Fix within a day", "Fix this week", "Minor"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(ghost_jobs, "configured_key", lambda: None)
    monkeypatch.setattr(workspace, "configured_key", lambda: None)
    monkeypatch.setenv("VOS_WORKFLOW_DB", str(tmp_path / "workflow.db"))


def get(client, path, **params):
    r = client.get(f"/api{path}", params=params)
    assert r.status_code == 200, (path, r.text[:300])
    return r.json()


def test_meta_lists_weeks_newest_first_with_their_warnings(client):
    m = get(client, "/meta")
    assert m["ready"] and m["dataset"]["original"]
    assert len(m["weeks"]) == 26 and m["weeks"][0]["value"] > m["weeks"][-1]["value"]
    assert sum(w["warnings"] for w in m["weeks"]) == 12
    assert [r["label"] for r in m["regions"]][0] == "Every region" and m["regions"][-1]["value"] == "Chain-wide (no store)"


def test_home_tells_the_week_in_plain_words(client):
    h = get(client, "/home", week=WEEK)
    assert h["total"] == 1504 and h["warnings"] == 1 and h["status"] == "Needs attention today" and h["tone"] == "red"
    assert len(h["problems"]) == 5 and all(p["urgency"] in URGENCY for p in h["problems"])
    assert [p["rank"] for p in h["problems"]] == [1, 2, 3, 4, 5]
    assert h["first"]["problem"] == h["problems"][0]["problem"] and len(h["first"]["history"]) == 6
    assert all(m["problem"] for m in h["latest_urgent"]) and h["where"]["by"] == "region"
    one = get(client, "/home", week=WEEK, region="East")
    assert one["where"]["by"] == "store" and one["total"] < h["total"]


def test_bad_week_or_region_is_refused(client):
    assert client.get("/api/home", params={"week": "2020-01-06"}).status_code == 404
    assert client.get("/api/home", params={"region": "Mars"}).status_code == 404


def test_what_to_fix_groups_every_complaint_once(client):
    f = get(client, "/fix", week=WEEK)
    assert f["counts"]["problems"] == len(f["items"]) and f["counts"]["fix_today"] >= 1
    sev = [i["severity"] for i in f["items"]]
    rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    assert [rank[s] for s in sev] == sorted(rank[s] for s in sev)
    assert len(f["warnings"]) == 1 and f["warnings"][0]["team"]
    ids = [i for g in f["items"] for i in g["ids"]]
    assert len(ids) == len(set(ids))
    shown = get(client, "/messages", week=WEEK, ids=",".join(f["items"][0]["ids"]))
    assert shown["total"] == len(f["items"][0]["ids"])


def test_messages_filter_page_and_download(client):
    allw = get(client, "/messages", week=WEEK, page_size=10)
    assert allw["total"] == 1504 and len(allw["items"]) == 10 and allw["pages"] == 151
    page2 = get(client, "/messages", week=WEEK, page_size=10, page=2)
    assert {i["id"] for i in page2["items"]}.isdisjoint({i["id"] for i in allw["items"]})
    first = allw["items"][0]
    assert first["severity"] == "critical" and first["urgency"] == "Fix today" and first["team"] and first["step"]
    crit = get(client, "/messages", week=WEEK, severity="critical", channel="online_review")
    assert crit["total"] and all(i["severity"] == "critical" and i["channel"] == "Online review" for i in crit["items"])
    several = get(client, "/messages", week=WEEK, severity="critical,high")
    assert several["total"] > crit["total"]
    review = get(client, "/messages", week=WEEK, preset="review", review="any")
    assert review["total"] and all(i["check_reasons"] for i in review["items"])
    assert {"unsure_problem", "unsure_store", "not_english"} <= set(review["counts"])
    complaints = get(client, "/messages", week=WEEK, preset="complaints")
    assert 0 < complaints["total"] < allw["total"]
    csv = client.get("/api/messages.csv", params={"week": WEEK, "severity": "critical"})
    assert csv.status_code == 200 and "attachment" in csv.headers["content-disposition"]
    assert len(pd.read_csv(io.StringIO(csv.text))) == get(client, "/messages", week=WEEK, severity="critical")["total"]
    assert client.get("/api/messages", params={"preset": "everything"}).status_code == 422


def test_warnings_show_only_what_was_known_then(client):
    w = get(client, "/warnings", week=WEEK)
    cur = w["current"][0]
    assert cur["observed"] > cur["expected"] and cur["math"]["decision"]
    assert all(h["week"] <= WEEK for h in w["history"])
    d = get(client, "/warnings/detail", week=WEEK, key=cur["key"])
    assert d["known_on"] == "24 May 2026" and d["series"][-1]["is_warning_week"]
    assert d["evidence"] and d["evidence_total"] >= len(d["evidence"])
    assert client.get("/api/warnings/detail", params={"week": WEEK, "key": "nope"}).status_code in (404, 422)
    early = get(client, "/warnings", week="2026-03-30")
    assert all(h["week"] <= "2026-03-30" for h in early["history"])
    html = client.get("/api/replay.html", params={"week": WEEK, "region": "East"})
    assert html.status_code == 200 and "<html" in html.text.lower() and "__DATA__" not in html.text


def test_one_store(client):
    stores = get(client, "/stores", week=WEEK)["stores"]
    assert len(stores) == len({s["id"] for s in stores}) and stores == sorted(stores, key=lambda s: s["name"])
    s = get(client, "/store", week=WEEK, id="ST-D69EG")
    assert s["name"] == "Saffron Market Kankarbagh" and s["kpis"]["warnings"] >= 1 and s["comparison"]
    assert client.get("/api/store", params={"week": WEEK, "id": "ST-NOPE"}).status_code == 404


def test_reports_and_downloads(client):
    r = get(client, "/reports", week=WEEK)
    assert r["choices"] and r["first"] and r["ranked"] and r["metrics"]
    for f in [f for f in r["files"] if f["available"]]:
        got = client.get("/api/reports/file", params={"week": WEEK, "scope": r["scope"], "kind": f["kind"]})
        assert got.status_code == 200 and len(got.content) > 500, f["kind"]
    z = client.get("/api/reports/zip", params={"week": WEEK})
    assert z.status_code == 200 and z.content[:2] == b"PK"
    c = get(client, "/compare", week=WEEK)
    assert [m["label"] for m in c["metrics"]][0] == "Messages" and c["metrics"][0]["value"] == 1504
    assert len(c["regions"]) == 5 and sum(int(sum(v for k, v in row.items() if k != "region")) for row in c["by_region"]) == c["total"]


def test_try_a_complaint_and_a_file(client):
    opts = get(client, "/try/options")
    assert opts["channels"] and opts["stores"]
    r = client.post("/api/try/classify", json={"text": "found a cockroach near the bread shelf, very dirty"}).json()
    assert r["problem"].startswith("Hygiene") and r["urgency"] in URGENCY and r["candidates"] and r["next_step"]
    assert client.post("/api/try/classify", json={"text": ""}).status_code == 422
    csv = "text,store_id\nfreezer band hai ice cream melt,ST-D69EG\nstaff was rude at billing,\n"
    out = client.post("/api/try/file", files={"file": ("x.csv", csv.encode(), "text/csv")}).json()
    assert out["counts"]["total"] == 2 and len(out["rows"]) == 2 and out["csv"].count("\n") >= 2
    bad = client.post("/api/try/file", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert bad.status_code == 422 and "text" in bad.json()["detail"]


def test_corrections_are_checked_and_can_be_removed(client):
    tax = get(client, "/taxonomy")
    assert tax["problems"] and [s["label"] for s in tax["severities"]] == ["Fix today", "Fix within a day", "Fix this week", "Minor"]
    item = get(client, "/messages", week=WEEK, page_size=1)["items"][0]
    body = {"feedback_id": item["id"], "problem_id": tax["problems"][0]["value"], "severity": "high", "actionable": 1, "reason": "test"}
    assert client.post("/api/corrections", json={**body, "severity": "extreme"}).status_code == 422
    assert client.post("/api/corrections", json=body).status_code == 200
    fixed = get(client, "/messages", week=WEEK, ids=item["id"])["items"][0]
    assert fixed["corrected"] and fixed["technical"]["correction"]["severity"] == "high"
    assert fixed["severity"] == item["severity"]                  # the official answer is never changed
    assert client.request("DELETE", f"/api/corrections/{item['id']}").status_code == 200
    assert not get(client, "/messages", week=WEEK, ids=item["id"])["items"][0]["corrected"]


def test_dataset_check_refuses_a_bad_folder(client, tmp_path):
    out = client.post("/api/datasets/check", json={"path": str(tmp_path)}).json()
    assert not out["validation"]["ok"] and out["validation"]["errors"]
    ds = get(client, "/datasets")
    assert ds["active"]["dataset_key"] == "original" and len(ds["required"]) == 5


def test_judges_pages(client):
    info = get(client, "/lab/detector", week=WEEK)
    assert info["default"] == WEEK and "detect.py" in info["command"]
    cmds = get(client, "/lab/commands")
    assert "detect.py" in cmds["one_week"] and "for w in" in cmds["all_weeks"] and "evaluate.py" in cmds["evaluator"]
    s = get(client, "/lab/scores")
    assert 0 < s["classification"] <= 1 and len(s["languages"]) == 4 and s["simulation"]["worlds"] > 0
    m = get(client, "/lab/method")
    assert m["dataset"]["rows"] == 39769 and m["how"] and "max_severity" in m["priority_formula"]


def wait_for(client, path, key="pending"):
    for _ in range(300):
        job = get(client, path)
        if not job[key]:
            return job
        time.sleep(0.1)
    raise AssertionError("Ghost Manager did not finish")


def test_ghost_manager_looks_into_a_warning_offline(client):
    jobs = get(client, "/ghost", week=WEEK)["jobs"]
    assert len(jobs) == 1 and jobs[0]["title"]
    job = wait_for(client, f"/ghost/job/{jobs[0]['id']}")
    assert not job["error"] and job["report"]["mode"] == "Offline" and job["report"]["evidence"]
    assert not job["can_retry"]                                    # no key, so no online retry is offered
    html = client.get(f"/api/ghost/job/{job['id']}/download", params={"kind": "html"})
    assert html.status_code == 200 and "attachment" in html.headers["content-disposition"]
    assert client.get(f"/api/ghost/job/{job['id']}/download", params={"kind": "json"}).json()["store_id"]
    assert get(client, "/ghost", week="2026-03-30")["jobs"] == []


def test_ghost_manager_practice_incident(client):
    assert get(client, "/ghost/demo")["gemini"] is False
    job = client.post("/api/ghost/demo").json()
    assert job["id"].startswith("demo-") and job["demo"]
    done = wait_for(client, f"/ghost/job/{job['id']}")
    assert done["report"] and done["report"]["simulated"] and done["detected"]
    assert client.request("DELETE", f"/api/ghost/demo/{job['id']}").json() == {"ok": True}


def test_bad_dates_are_refused_in_plain_words_not_a_crash(client):
    for path, params in [("/home", {"week": "garbage"}), ("/email/preview", {"week": "bad"}),
                         ("/messages", {"week": WEEK, "when": "range", "start": "bad", "end": "2026-05-20"}),
                         ("/messages", {"week": WEEK, "when": "range", "start": "2026-05-20", "end": "2026-05-01"})]:
        r = client.get(f"/api{path}", params=params)
        assert r.status_code == 422 and isinstance(r.json()["detail"], str), (path, r.text[:200])
    r = client.post("/api/lab/detector", json={"day": "2026-13-45"})
    assert r.status_code == 422 and "not a real date" in r.json()["detail"]
    ok = get(client, "/messages", week=WEEK, when="range", start="2026-05-01", end="2026-05-20")
    assert ok["total"] > 0


def test_csv_cells_never_run_as_spreadsheet_formulas():
    from api.dashboard import safe_csv
    text = safe_csv(pd.DataFrame({"text": ["=HYPERLINK(\"x\")", "+1", "-2", "@SUM(A1)", "fine"], "n": [1, 2, 3, 4, 5]}))
    cells = [line.split(",")[0].strip('"') for line in text.splitlines()[1:]]
    assert cells == ["'=HYPERLINK(\"\"x\"\")", "'+1", "'-2", "'@SUM(A1)", "fine"]


def test_messages_without_a_store_have_one_name(client):
    d = get(client, "/compare", week=WEEK)
    names = [r["region"] for r in d["by_region"]]
    assert "Store not identified" not in names
    assert names[-1] == "Online orders (no store)" or "Online orders (no store)" not in names


def test_weekly_actions_follow_scope_and_keep_store_warnings(client):
    east = get(client, "/reports", week=WEEK, scope="East")
    plan = east["actions"]
    assert [a["problem_id"] for a in plan[:5]] == [p["problem_id"] for p in east["ranked"]]
    warning = next(a for a in plan if a["problem_id"] == "IT17")
    assert "Kankarbagh" in warning["follow_up"] and warning["verification"]
    for a in plan:
        assert a["team"] and a["step"] and a["quote"]["id"]
        assert WEEK <= a["quote"]["when"][:10] <= "2026-05-24"
    early = get(client, "/reports", week="2026-03-30", scope="East")["actions"]
    assert early and all(a["previous"] is None and not a["warnings"] for a in early)
    online = get(client, "/reports", week=WEEK, scope="Chain-wide")["actions"]
    assert online and all(a["stores"] == 0 and "chain level" in a["where"] for a in online)
