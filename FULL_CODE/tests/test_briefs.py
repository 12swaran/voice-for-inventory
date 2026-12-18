"""Every generated brief: one page, trend arrows, the escalation rule, scopes and appendices (faults F3-F6)."""
import html
import re

import pandas as pd
import pytest
from conftest import FULL_CODE
from pypdf import PdfReader

from voice.backend import SEVERITY, summary
from voice.escalation import (
    CHAIN_WIDE,
    brief_scope,
    escalation_rule,
    is_escalated,
    is_watch,
    precision_statement,
)
from voice.reports import prepare_region_brief, trend_direction, trend_text

REPORTS = FULL_CODE / "artifacts" / "reports"


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


@pytest.fixture(scope="module")
def data():
    m = pd.read_csv(FULL_CODE / "artifacts" / "feedback_enriched.csv", parse_dates=["created_at", "week_start"], low_memory=False)
    f = pd.read_csv(FULL_CODE / "artifacts" / "alerts_detailed.csv")
    return m.assign(scope=brief_scope(m), week=m["week_start"].dt.strftime("%Y-%m-%d")), f


@pytest.fixture(scope="module")
def pdfs():
    return {p.stem: [flat(x.extract_text()) for x in PdfReader(p).pages] for p in sorted(REPORTS.glob("*.pdf"))}


def test_every_week_has_one_page_for_each_scope(data, pdfs):
    m, _ = data
    want = {f"{w}_{s}" for w in m["week"].unique() for s in [*m["region"].dropna().unique(), CHAIN_WIDE]}
    assert set(pdfs) == want == {p.stem for p in REPORTS.glob("*.html")} and len(want) == 156
    assert {len(pages) for pages in pdfs.values()} == {1}
    for p in REPORTS.glob("*.html"):
        t = p.read_text(encoding="utf-8")
        assert "page-break" not in t and "break-before" not in t and "break-after" not in t, p.name


def test_every_concern_has_an_arrow_that_matches_its_number(pdfs):
    first = min(pdfs)[:10]
    for stem, (text,) in pdfs.items():
        t = (REPORTS / f"{stem}.html").read_text(encoding="utf-8")
        marks = re.findall(r"data-trend='(\w+)'>(.*?)</b>", t)
        concerns = len(re.findall(r"#\d IT\d\d ", text))
        assert 1 <= concerns <= 5 and len(marks) == concerns, stem
        words = re.findall(r"(UP|DOWN|FLAT) ([+-]\d+\.\d) pp vs last week|n/a \(no prior week\)", text)
        assert len(words) == concerns, stem
        for (kind, inner), (word, number) in zip(marks, words):
            if stem.startswith(first):
                assert kind == "none" and "n/a (no prior week)" in inner and not word
                continue
            x = float(number)
            assert kind == word.lower() == ("flat" if abs(x) < 0.5 else "up" if x > 0 else "down"), (stem, x)
            assert "aria-label=" in inner and f"{x:+.1f} pp" in inner and {"up": "↑", "down": "↓", "flat": "→"}[kind] in inner


def test_trend_band_edges():
    assert [trend_direction(x) for x in (0.5, 0.49, 0.44, 0.0, -0.44, -0.5, None, float("nan"))] == ["up", "up", "flat", "flat", "flat", "down", "none", "none"]
    assert trend_text(None) == "n/a (no prior week)"


def test_every_brief_prints_the_rule_and_the_precision_statement(pdfs):
    for stem, (text,) in pdfs.items():
        t = html.unescape((REPORTS / f"{stem}.html").read_text(encoding="utf-8"))
        for wanted in (escalation_rule(), precision_statement()):
            assert wanted in t and flat(wanted) in text, stem


def test_appendices_hold_exactly_the_escalations_and_the_watch_list(data):
    m, _ = data
    serious = m[is_escalated(m) | is_watch(m)]
    assert set(serious["severity"]) == {"high", "critical"} and len(serious) == m["severity"].isin(["high", "critical"]).sum()
    seen = 0
    groups = dict(tuple(serious.groupby(["week", "scope"])))
    for p in (REPORTS / "appendix").glob("*.html"):
        week, scope = p.stem.removesuffix("_appendix").split("_")
        esc, watch = p.read_text(encoding="utf-8").split("<h2>Watch list")
        ids = [re.findall(r"data-id='([^']+)'", part) for part in (esc, watch)]
        g = groups.get((week, scope), serious.iloc[:0])
        assert sorted(ids[0]) == sorted(g.loc[is_escalated(g), "feedback_id"]) and sorted(ids[1]) == sorted(g.loc[is_watch(g), "feedback_id"]), p.name
        pdf = "".join(x.extract_text() for x in PdfReader(p.with_suffix(".pdf")).pages)
        assert all(i in pdf for i in ids[0] + ids[1]), p.name
        seen += len(ids[0]) + len(ids[1])
    assert seen == len(serious)


def test_brief_links_to_its_appendix():
    for stem in ("2026-05-18_East", "2026-05-18_Chain-wide"):
        link = PdfReader(REPORTS / f"{stem}.pdf").pages[0]["/Annots"][0].get_object()["/A"]
        assert link["/S"] == "/GoToR" and (REPORTS / link["/F"]).is_file()
        target = re.search(r"href='([^']+)'", (REPORTS / f"{stem}.html").read_text(encoding="utf-8"))[1]
        assert (REPORTS / target).is_file()


def test_escalation_matches_the_official_precision_definition(data):
    m, _ = data
    assert is_escalated(m).equals(m["actionable"].eq(1) & m["severity"].isin(["high", "critical"]))
    assert not (is_escalated(m) & is_watch(m)).any()


def test_each_actionable_record_is_in_exactly_one_brief(data):
    m, f = data
    r = pd.read_csv(REPORTS / "reconciliation.csv")
    scopes = [c for c in r.columns if c not in ("week_start", "sum_of_briefs", "actionable_in_dataset")]
    assert (r[scopes].sum(axis=1) == r["actionable_in_dataset"]).all() and r["actionable_in_dataset"].sum() == m["actionable"].sum()
    got = m[m["actionable"].eq(1)].groupby(["week", "scope"]).size().unstack(fill_value=0)
    assert (got[scopes].to_numpy() == r[scopes].to_numpy()).all()
    online = m[m["scope"].eq(CHAIN_WIDE) & m["actionable"].eq(1)]
    assert len(online) and online["store_id_resolved"].isna().all()
    b = prepare_region_brief(m, f, "2026-05-18", CHAIN_WIDE, summary_fn=summary, severity_rank=SEVERITY)
    assert b["top_concerns"] and all(c["actionable_count"] > 0 for c in b["top_concerns"])
