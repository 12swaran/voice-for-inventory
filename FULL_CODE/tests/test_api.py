"""The offline API answers every endpoint with the network blocked (fault F17)."""
import logging
import socket

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def test_read_only_endpoints(client):
    assert "escalation_rule" in client.get("/").json()
    w = client.get("/weeks").json()
    assert len(w["weeks"]) == 26 and len(w["scopes"]) == 6
    for scope in w["scopes"]:
        r = client.get(f"/briefs/2026-05-18/{scope}")
        assert r.status_code == 200 and r.json()["top_concerns"], scope
    assert float(client.get("/briefs/2026-05-18/East").headers["X-Response-Time-Ms"]) < 100      # second request: already in memory
    assert len(client.get("/flags").json()) == 12 and len(client.get("/flags", params={"week": "2026-05-18"}).json()) == 1
    r = client.get("/incidents", params={"store_id": "ST-D69EG", "issue_type_id": "IT17", "limit": 5}).json()
    assert r["total"] >= 1 and all(i["store_id"] == "ST-D69EG" for i in r["incidents"])


def test_bad_requests_are_refused(client):
    assert client.get("/briefs/2020-01-06/East").status_code == 404 and client.get("/briefs/2026-05-18/Mars").status_code == 404
    assert client.get("/incidents", params={"from_day": "2026-13-45"}).status_code == 422
    assert client.post("/classify", json={"text": "   "}).status_code == 422 and client.post("/classify", json={}).status_code == 422
    assert client.delete("/incidents").status_code == 405


@pytest.mark.parametrize("language,text,issue", [
    ("hi", "Kothrud store mein billing counter pe bahut lambi line thi, 40 minute wait karna pada", "IT01"),
    ("ta", "freezer velai seyyala, ice cream ellam urugi pochu", "IT10"),
    ("mr", "kothrud store madhe dudh kharab nighala, expiry date ulatun geli hoti", "IT16"),
])
def test_classify_three_languages(client, caplog, language, text, issue):
    with caplog.at_level(logging.INFO, logger="vos.api"):
        r = client.post("/classify", json={"text": text, "channel": "in_app"})
    body = r.json()
    assert r.status_code == 200 and body["severity"] in ("low", "medium", "high", "critical") and body["actionable"] in (0, 1) and body["owner_function"]
    assert "POST /classify 200" in caplog.text and float(r.headers["X-Response-Time-Ms"]) < 1000
    assert body["issue_type_id"] == issue


def test_classify_works_from_the_zip_without_the_model_copies(client, monkeypatch, tmp_path):
    """The zip leaves trained_models/components/ out, so /classify must read the store list and taxonomy from data/."""
    from api import main
    main._model_data.cache_clear()
    monkeypatch.setattr(main, "MODEL_DATA", tmp_path / "not_in_the_zip")
    try:
        r = client.post("/classify", json={"text": "freezer band hai, ice cream melt ho gaya", "channel": "in_app"})
        assert r.status_code == 200 and r.json()["issue_type_id"] == "IT10"
        main._model_data.cache_clear()
        monkeypatch.setattr(main, "PACK_DATA", tmp_path / "no_data_either")
        r = client.post("/classify", json={"text": "freezer band hai", "channel": "in_app"})
        assert r.status_code == 503 and "data/ folder" in r.json()["detail"]
    finally:
        main._model_data.cache_clear()
