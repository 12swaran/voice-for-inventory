"""The one escalation rule used by the briefs, the website, the API and the precision statement.

Values come from configs/product.json. `escalation_rule()` is the exact wording printed in the README and every brief.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from settings import load_settings

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "evidence"
CHAIN_WIDE = "Chain-wide"          # brief scope for records without a store: Digital and online orders
_ORDER = ("critical", "high", "medium", "low")


def _rule() -> dict:
    return load_settings("product")["escalation"]


def escalation_rule() -> str:
    r = _rule()
    sev = [s for s in _ORDER if s in r["severities"]]
    times = "; ".join(f"{s}: {r['suggested_cadence'][s][0].lower()}{r['suggested_cadence'][s][1:]}" for s in sev)
    names = " or ".join(reversed(sev))
    text = (f"Escalate a record when it is {'actionable and ' if r['require_actionable'] else ''}rated {names} ({times}). "
            "Escalate a store and issue when the H_final detector raises an alert. ")
    if r["require_actionable"]:
        text += (f"Records rated {names} that are not actionable go to a watch list that needs verification: "
                 "they are always listed but never counted as escalations. ")
    return text + "The times are a suggested cadence, not company policy."


def is_serious(df: pd.DataFrame) -> pd.Series:
    return df["severity"].isin(_rule()["severities"])


def is_escalated(df: pd.DataFrame) -> pd.Series:
    """Individual escalations: the same set the official precision statement measures."""
    s = is_serious(df)
    return s & df["actionable"].eq(1) if _rule()["require_actionable"] else s


def is_watch(df: pd.DataFrame) -> pd.Series:
    """Serious but not actionable: listed for verification, not counted as an escalation."""
    return is_serious(df) & ~is_escalated(df)


def brief_scope(df: pd.DataFrame) -> pd.Series:
    """The single weekly brief that covers each record: its store's region, else the chain-wide brief."""
    return df["region"].where(df["region"].notna(), CHAIN_WIDE)


def load_evidence(name: str) -> dict:
    """Measured results committed in docs/evidence/. Every number shown as a result is read from there."""
    return json.loads((EVIDENCE / f"{name}.json").read_text(encoding="utf-8"))


def precision_statement() -> str:
    p = load_evidence("validation")["precision_statement"]
    return (f"Precision on held-out weeks 11-13: {100 * p['escalated_truly_actionable']:.1f}% of {p['escalated_records']} records we marked actionable truly were; "
            f"{100 * p['escalated_high_or_critical_truly_actionable']:.1f}% of {p['escalated_high_or_critical']} actionable high/critical records.")
