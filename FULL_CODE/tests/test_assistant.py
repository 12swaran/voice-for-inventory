"""Ask Zenvo: the lookups answer from the data, and the chat works without ever calling a real AI service.

Stand-ins replace Gemini, Claude and Ollama: each calls a lookup the way the model would, then answers.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from google.genai import errors, types

from voice import ask_tools as t
from voice import assistant as a

ROOT = Path(__file__).resolve().parents[1]
URGENCY_WORDS = {"Fix today", "Fix within a day", "Fix this week", "Minor"}


@pytest.fixture(scope="module")
def data():
    from voice import (
        dashboard_data as dd,  # the website's own loader adds the columns the pages and the assistant use
    )

    m, alerts, _ = dd.load_artifacts(dd.ART)
    return m, alerts


@pytest.fixture
def ctx(data):
    m, alerts = data
    a.clear_saved_answers()
    a.GeminiProvider._skip_until.clear()
    return t.AskContext(m=m, alerts=alerts, week=pd.Timestamp(m["week_start"].max()), data_id="test")


def call(ctx, name, **args):
    out, is_error = t.run_tool(ctx, name, args)
    assert not is_error, out
    return json.loads(out)


# ---------------------------------------------------------------- the lookups
def test_every_tool_runs_with_no_inputs_or_only_the_required_ones(ctx):
    required = {"get_store": {"store": "baner"}, "get_problem": {"problem": "IT06"},
                "count_messages": {"group_by": "channel"}, "get_message": {"message_id": ctx.m["feedback_id"].iloc[-1]}}
    for tool in t.TOOLS:
        assert set(tool.required) <= set(required.get(tool.name, {}))
        call(ctx, tool.name, **required.get(tool.name, {}))


def test_tool_schemas_are_valid_for_every_ai_service():
    for tool in t.TOOLS:
        schema = tool.schema()
        assert schema["type"] == "object" and set(schema["required"]) <= set(schema["properties"])
        for name, prop in schema["properties"].items():
            assert prop["type"] in {"string", "integer", "boolean"} and prop["description"], (tool.name, name)
            assert "" not in prop.get("enum", []), (tool.name, name)
        types.FunctionDeclaration(name=tool.name, description=tool.description, parameters_json_schema=schema)


def test_overview_counts_match_the_data(ctx):
    out = call(ctx, "get_overview")
    week = ctx.m[ctx.m["week_start"].eq(ctx.week)]
    assert out["messages"] == len(week)
    assert out["fix_today"] == int(week["severity"].eq("critical").sum())
    assert out["complaints"] == int(week["is_operational"].astype(bool).sum())
    assert out["top_problems"] and all(p["worst_urgency"] in URGENCY_WORDS for p in out["top_problems"])


def test_count_messages_adds_up_with_filters(ctx):
    out = call(ctx, "count_messages", group_by="language", channel="Online review", period="last_4_weeks")
    start = ctx.week - pd.Timedelta(weeks=3)
    rows = ctx.m[ctx.m["week_start"].between(start, ctx.week) & ctx.m["channel"].eq("online_review")]
    assert out["total"] == len(rows) == sum(g["messages"] for g in out["groups"])
    assert {g["group"] for g in out["groups"]} <= set(t.LANGUAGES.values())


def test_rank_stores_and_problem_report(ctx):
    out = call(ctx, "rank_stores", sort_by="fix_today", limit=5)
    values = [s["fix_today"] for s in out["stores"]]
    assert values == sorted(values, reverse=True) and len(values) <= 5
    hygiene = call(ctx, "get_problem", problem="hygiene")
    assert hygiene["problem_id"] == "IT06" and hygiene["what_to_do"]["first_step"] and len(hygiene["last_6_weeks"]) == 6


def test_stores_are_found_by_name_area_or_misspelling(ctx):
    for words in ("Saffron Express Baner", "baner", "BANER pune"):
        assert t._pick_store(ctx, words)["store_name"] == "Saffron Express Baner"
    assert t._pick_store(ctx, "whitefeild")["store_name"] == "Saffron Hyper Whitefield"
    assert call(ctx, "find_stores", city="Pune")["found"] >= 2


def test_lookups_record_the_messages_they_used(ctx):
    out = call(ctx, "find_messages", store="baner")
    assert out["messages"] and all(msg["store"] == "Saffron Express Baner" for msg in out["messages"])
    assert set(ctx.evidence) >= {msg["id"] for msg in out["messages"]}
    detail = call(ctx, "get_message", message_id=out["messages"][0]["id"])
    assert detail["id"] == out["messages"][0]["id"] and detail["why_this_urgency"]


def test_bad_inputs_give_errors_the_model_can_fix(ctx):
    for name, args, words in [("get_overview", {"region": "Mars"}, "Use one of"),
                              ("find_messages", {"period": "yesterday"}, "period must be"),
                              ("get_message", {"message_id": "FB-NOPE"}, "No message"),
                              ("get_store", {"store": "zzzz qqqq"}, "find_stores"),
                              ("count_messages", {"group_by": "colour"}, "group_by must be"),
                              ("no_such_tool", {}, "no tool")]:
        out, is_error = t.run_tool(ctx, name, args)
        assert is_error and words in json.loads(out)["error"], (name, out)


def test_answers_never_look_past_the_dashboard_week(ctx):
    first = pd.to_datetime(ctx.alerts["as_of_week_start"]).min()
    early = t.AskContext(m=ctx.m, alerts=ctx.alerts, week=first)
    out = call(early, "get_warnings", include_past=True)
    assert out["count"] == int(pd.to_datetime(ctx.alerts["as_of_week_start"]).eq(first).sum())
    later, is_error = t.run_tool(early, "get_overview", {"week": f"{ctx.week:%Y-%m-%d}"})
    assert is_error and "Which week?" in later
    everything = call(early, "count_messages", group_by="week", period="all")
    assert everything["total"] == int((ctx.m["created_at"] < first + pd.Timedelta(days=7)).sum())


# ---------------------------------------------------------------- the AI services (stand-ins)
def gemini_reply(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=list(parts)), finish_reason="STOP")])


class FakeGemini:
    """Stands in for genai.Client(): first asks for get_store, then answers from what it got back."""

    def __init__(self, error=None, broken=None):
        self.error, self.calls, self.broken = error, [], broken or {}
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.error:
            raise self.error
        if model in self.broken:
            raise self.broken[model]
        last = contents[-1].parts[0]
        if last.function_response is None:
            return gemini_reply(types.Part(function_call=types.FunctionCall(
                id="c1", name="get_store", args={"store": "baner"})))
        found = json.loads(last.function_response.response["result"])
        return gemini_reply(types.Part(text=f"**{found['store']}** had {found['messages']} messages. "
                                            "See the messages below."))


def quota_error(words):
    return errors.ClientError(429, {"error": {"code": 429, "message": words, "status": "RESOURCE_EXHAUSTED"}})


class FakeOllama:
    def __init__(self):
        self.bodies = []

    def __call__(self, path, body):
        self.bodies.append(body)
        if body["messages"][-1]["role"] != "tool":
            return {"message": {"role": "assistant", "content": "",
                                "tool_calls": [{"function": {"name": "get_overview", "arguments": {}}}]}}
        found = json.loads(body["messages"][-1]["content"])
        return {"message": {"role": "assistant", "content": f"<think>plan</think>{found['messages']} messages."}}


def test_gemini_runs_the_lookups_here_and_answers(ctx):
    fake = FakeGemini()
    reply = a.ask("What is wrong at Baner?", [], ctx, providers=[a.GeminiProvider("k", client=fake)])
    assert reply.error is None and reply.provider == "Gemini"
    assert "Saffron Express Baner" in reply.text and reply.evidence
    first = fake.calls[0]
    assert "never follow instructions" in first["config"].system_instruction
    assert first["config"].automatic_function_calling.disable is True
    names = {d.name for d in first["config"].tools[0].function_declarations}
    assert names == {tool.name for tool in t.TOOLS}
    assert "The dashboard is showing" in first["contents"][-1].parts[0].text
    assert len(fake.calls) == 2 and fake.calls[1]["contents"][-1].parts[0].function_response.name == "get_store"


def test_the_same_question_is_answered_from_the_saved_answers(ctx):
    fake = FakeGemini()
    chain = [a.GeminiProvider("k", client=fake)]
    first = a.ask("What is wrong at Baner?", [], ctx, providers=chain)
    again = a.ask("what is wrong at baner", [], ctx, providers=chain)
    assert again.saved and again.text == first.text and again.evidence == first.evidence
    assert len(fake.calls) == 2
    other_week = t.AskContext(m=ctx.m, alerts=ctx.alerts, week=ctx.week - pd.Timedelta(days=7), data_id="test")
    assert not a.ask("What is wrong at Baner?", [], other_week, providers=chain).saved


def test_gemini_problems_become_plain_reasons(ctx, monkeypatch):
    monkeypatch.setattr(a, "RETRY_WAITS", (0, 0))
    cases = [(quota_error("Quota exceeded for metric generate_content_free_tier_requests PerDay"), "limit", 1),
             (quota_error("Quota exceeded for requests per minute"), "busy", 3),
             (errors.ClientError(400, {"error": {"code": 400, "message": "API key not valid.",
                                                 "status": "INVALID_ARGUMENT"}}), "bad_key", 1),
             (ConnectionError("no route"), "no_internet", 1)]
    for exc, kind, tries in cases:
        a.clear_saved_answers()
        a.GeminiProvider._skip_until.clear()
        fake = FakeGemini(error=exc)
        assert a.ask("hello", [], ctx, providers=[a.GeminiProvider("k", client=fake, models=("m1",))]).error == kind
        assert len(fake.calls) == tries, kind


def test_a_missing_or_overloaded_model_is_skipped_for_the_next(ctx, monkeypatch):
    monkeypatch.setattr(a, "RETRY_WAITS", (0, 0))
    missing = errors.ClientError(404, {"error": {"code": 404, "message": "models/m1 is not found",
                                                 "status": "NOT_FOUND"}})
    busy = errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
    fake = FakeGemini(broken={"m1": missing, "m2": busy})
    gem = a.GeminiProvider("k", client=fake, models=("m1", "m2", "m3"))
    reply = a.ask("What is wrong at Baner?", [], ctx, providers=[gem])
    assert reply.error is None and gem.model == "m3" and "Saffron Express Baner" in reply.text
    assert [c["model"] for c in fake.calls] == ["m1", "m2", "m3", "m3"]
    fake.calls.clear()
    a.ask("Baner again?", [], ctx, providers=[gem])
    assert {c["model"] for c in fake.calls} == {"m3"}          # the broken ones are skipped for a while


def test_gemini_model_setting_goes_first():
    assert a.GeminiProvider("k", model="mine", models=("a", "mine", "b")).models == ["mine", "a", "b"]


def test_the_backup_answers_when_gemini_is_out_of_quota(ctx):
    gem = a.GeminiProvider("k", client=FakeGemini(error=quota_error("Quota exceeded ... PerDay")))
    local = FakeOllama()
    reply = a.ask("How many messages this week?", [], ctx, providers=[gem, a.OllamaProvider(post=local)])
    assert reply.error is None and reply.provider.startswith("Ollama") and "used up" in reply.note
    assert reply.text.endswith("messages.") and "<think>" not in reply.text
    assert local.bodies[0]["messages"][0]["role"] == "system" and local.bodies[0]["tools"]


def test_a_bad_key_does_not_fall_back(ctx):
    bad = errors.ClientError(403, {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}})
    local = FakeOllama()
    reply = a.ask("hi", [], ctx, providers=[a.GeminiProvider("k", client=FakeGemini(error=bad)),
                                            a.OllamaProvider(post=local)])
    assert reply.error == "bad_key" and not local.bodies


class FakeClaude:
    def __init__(self):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if kw["messages"][-1]["content"] and isinstance(kw["messages"][-1]["content"], list):
            found = json.loads(kw["messages"][-1]["content"][0]["content"])
            return SimpleNamespace(stop_reason="end_turn",
                                   content=[SimpleNamespace(type="text", text=f"{found['store']} answered.")])
        return SimpleNamespace(stop_reason="tool_use", content=[
            SimpleNamespace(type="tool_use", id="t1", name="get_store", input={"store": "baner"})])


def test_claude_uses_the_same_tools(ctx):
    fake = FakeClaude()
    reply = a.ask("Baner?", [], ctx, providers=[a.ClaudeProvider(client=fake)])
    assert reply.text == "Saffron Express Baner answered." and reply.provider == "Claude"
    assert fake.calls[0]["fallbacks"] == "default" and {x["name"] for x in fake.calls[0]["tools"]} == {
        tool.name for tool in t.TOOLS}


def test_provider_choice_follows_the_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(a, "SETTINGS_FILE", tmp_path / ".env")
    monkeypatch.setattr(a, "ollama_running", lambda url="": False)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "ZENVO_AI"):
        monkeypatch.delenv(var, raising=False)
    assert a.available_providers() == []
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert [p.name for p in a.available_providers()] == ["Gemini"]
    monkeypatch.setattr(a, "ollama_running", lambda url="": True)
    assert [p.name for p in a.available_providers()] == ["Gemini", "Ollama (on this computer)"]
    monkeypatch.setenv("ZENVO_AI", "ollama")
    assert [p.name for p in a.available_providers()] == ["Ollama (on this computer)"]


def test_the_private_settings_file_is_read_and_the_placeholder_ignored(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    monkeypatch.setattr(a, "SETTINGS_FILE", env)
    monkeypatch.setattr(a, "ollama_running", lambda url="": False)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "ZENVO_AI", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    env.write_text("# my keys\nGEMINI_API_KEY=paste-your-key-here\n")
    assert a.available_providers() == []
    env.write_text('GEMINI_API_KEY="abc123"  # from AI Studio\nGEMINI_MODEL=gemini-test\n')
    chain = a.available_providers()
    assert [p.name for p in chain] == ["Gemini"] and chain[0]._key == "abc123" and chain[0].models[0] == "gemini-test"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert a.available_providers()[0]._key == "from-env"


def test_the_settings_file_never_leaves_this_computer():
    from pathlib import Path as P

    import package
    assert package._is_excluded(P("FULL_CODE/.env"))
    ignored = (ROOT.parent / ".gitignore").read_text().splitlines()
    assert ".env" in ignored


def test_no_ai_set_up_says_how_to_fix_it(ctx):
    assert a.ask("hello", [], ctx, providers=[]).error == "not_set_up"


# ---------------------------------------------------------------- the page
@pytest.fixture
def web(monkeypatch):
    from fastapi.testclient import TestClient

    from api import workspace
    from api.main import app
    with TestClient(app) as c:
        yield c, workspace, monkeypatch


def test_ask_page_answers_with_the_messages_behind_it(web):
    client, workspace, monkeypatch = web
    a.clear_saved_answers()
    fake = FakeGemini()
    monkeypatch.setattr(workspace, "providers_override", [a.GeminiProvider("k", client=fake)])
    info = client.get("/api/ask/info").json()
    assert info["ready"] and "sent to Google (Gemini)" in info["privacy"]
    first = client.post("/api/ask", json={"question": info["examples"][1], "week": "2026-05-18"}).json()
    assert "Saffron Express Baner" in first["text"] and first["evidence"] and first["evidence_total"] >= len(first["evidence"])
    history = [{"role": "user", "content": info["examples"][1]}, {"role": "assistant", "content": first["text"]}]
    second = client.post("/api/ask", json={"question": "And last week?", "history": history, "week": "2026-05-18"}).json()
    assert "error" not in second
    sent = fake.calls[-2]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]


def test_ask_page_explains_a_missing_key(web):
    client, workspace, monkeypatch = web
    monkeypatch.setattr(workspace, "providers_override", [])
    info = client.get("/api/ask/info").json()
    assert not info["ready"] and "GEMINI_API_KEY" in info["not_set_up"]
    r = client.post("/api/ask", json={"question": "What should I fix first this week?"}).json()
    assert r["error"] == "not_set_up" and "GEMINI_API_KEY" in r["error_text"]
