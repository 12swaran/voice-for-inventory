"""Plain words shared by the website's API and Ask Zenvo: how soon to fix something, and which way a problem is moving."""
from __future__ import annotations

# How soon a problem should be dealt with, in words a newcomer understands, and the badge colour for it.
URGENCY = {
    "critical": ("Fix today", "destructive"),
    "high": ("Fix within a day", "warning"),
    "medium": ("Fix this week", "info"),
    "low": ("Minor", "secondary"),
}


def urgency_words(severity: str) -> str:
    return URGENCY.get(str(severity).lower(), (str(severity).capitalize(), ""))[0]


def trend_words(trend_pp) -> tuple[str, str]:
    """Rising / falling / steady from the change in share of feedback (the brief's 0.5 pp flat band)."""
    try:
        value = float(trend_pp)
    except (TypeError, ValueError):
        return "No data", "flat"
    if value != value:  # NaN: no previous week
        return "No data", "flat"
    if value >= 0.5:
        return "Rising", "up"
    if value <= -0.5:
        return "Falling", "down"
    return "Steady", "flat"
