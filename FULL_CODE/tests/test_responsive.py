"""Responsive layout, accessible theme resilience, launcher, and UI consistency tests."""
from __future__ import annotations

from pathlib import Path
import re
import sys

import altair as alt
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
FULL_CODE = ROOT / "FULL_CODE"
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

import app as dashboard_app
import dashboard as launcher


def go(at, page: str, view: str | None = None) -> None:
    """Open a workspace and, when it has several views, one of them."""
    at.radio(key="workspace_page").set_value(page).run(timeout=30)
    if view:
        [r for r in at.main.radio if r.label == "View"][0].set_value(view).run(timeout=30)


def _collect_style_css(at) -> str:
    """Extract concatenated <style> blocks rendered into AppTest markdown elements."""
    blocks = [
        m.value
        for m in at.markdown
        if "<style>" in str(m.value)
    ]
    assert blocks, "Expected responsive CSS <style> block to be rendered by app.main()"
    return "\n".join(blocks)


def test_dashboard_launcher_explicit_light_theme_args():
    cmd = launcher.build_launch_command(["--server.port", "8505"])
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert Path(cmd[4]).resolve() == (FULL_CODE / "app.py").resolve()
    joined = " ".join(cmd)
    for flag in [
        "--theme.base light",
        "--theme.primaryColor #006f66",
        "--theme.backgroundColor #f8f8f3",
        "--theme.secondaryBackgroundColor #ffffff",
        "--theme.textColor #102f32",
        "--server.port 8505",
    ]:
        assert flag in joined


def test_responsive_css_breakpoints_and_accessible_rules():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(FULL_CODE / "app.py")).run(timeout=30)
    assert not at.exception
    css = _collect_style_css(at)

    # Light-mode resilience even if directly streamlit-run without launcher flags
    assert "color-scheme: light;" in css
    assert "var(--vos-ink)" in css
    assert "opacity: 1 !important;" in css
    assert '[data-testid="stAlert"]' in css
    assert '[data-testid="stMetricDelta"]' in css

    # Accessible keyboard focus rings
    assert ":focus-visible" in css
    assert "outline: 3px solid var(--vos-primary)" in css

    # Responsive KPI grids & no-clip / wrapping rules
    assert '[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])' in css
    assert "white-space: normal !important;" in css
    assert "text-overflow: clip !important;" in css
    assert "overflow-wrap: break-word;" in css

    # Tablet (641px-1024px) and <=900px full-width column reset (prevents narrow stacked columns)
    assert "@media (max-width: 1024px) and (min-width: 641px)" in css
    assert "@media (max-width: 900px)" in css
    assert "width: 100% !important;" in css
    assert "min-width: 100% !important;" in css
    assert "flex: 1 1 100% !important;" in css

    # Mobile <=640px 2-column compact KPI grid with full-width hero card on 5-KPI rows
    assert "@media (max-width: 640px)" in css
    assert "grid-template-columns: repeat(2, minmax(0, 1fr)) !important;" in css
    assert "grid-column: 1 / -1;" in css

    # Filter expander 2x2 tablet grid excluding KPI expanders
    assert '[data-testid="stExpander"]:not(:has([data-testid="stMetric"])) [data-testid="stHorizontalBlock"]' in css


def test_chart_style_helper_uses_light_high_contrast_config():
    df = pd.DataFrame({"x": ["A", "B"], "y": [3, 7]})
    base = alt.Chart(df).mark_bar().encode(x="x:N", y="y:Q", color="x:N")

    styled = dashboard_app._style_chart(base, height=250, legend_bottom=True, label_limit=220)
    spec = styled.to_dict()
    assert spec["height"] == 250
    assert spec["config"]["background"] == "#ffffff"
    assert spec["config"]["axis"]["labelColor"] == "#71717a"
    assert spec["config"]["axis"]["titleColor"] == "#27272a"
    assert spec["config"]["axis"]["labelLimit"] == 220
    assert spec["config"]["legend"]["orient"] == "bottom"
    assert spec["config"]["legend"]["direction"] == "horizontal"


@pytest.mark.parametrize("page", dashboard_app.PAGES)
def test_every_workspace_renders_cleanly_direct_run(page: str, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("VOS_WORKFLOW_DB", str(tmp_path / "workflow.db"))
    at = AppTest.from_file(str(FULL_CODE / "app.py")).run(timeout=30)
    assert not at.exception

    if page != "Overview":
        at.radio(key="workspace_page").set_value(page).run(timeout=30)
        assert not at.exception

    if page != "Overview":   # Home opens with the week's headline instead of a page title
        assert at.title[0].value == dashboard_app.PAGE_LABELS[page]
    assert len(at.caption) >= 1


def test_evaluation_page_reflects_eight_factor_priority_formula():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(FULL_CODE / "app.py")).run(timeout=30)
    go(at, "Evaluation lab", "Method and records")
    assert not at.exception

    body = "\n".join(str(m.value) for m in at.markdown)
    assert "20 * actionable_frac" not in body
    assert "<95" in body
    assert "mean_severity_rank" in body
    assert "affected_stores" in body
    assert "emerging_alerts" in body
    assert "evidence_count" in body
    assert re.search(r"15 \* actionable_frac", body)


def test_site_answers_only_to_this_computer():
    import tomllib
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "localhost" and cfg["browser"]["gatherUsageStats"] is False and cfg["theme"]["base"] == "light"
