"""HTML building blocks in the style of shadcn/ui: badge, card, table and field.

The dashboard draws these with st.html. The class names match the rules at the end of ui/theme.css.
No Streamlit here, so the pieces can be tested on their own.
"""
from __future__ import annotations

from html import escape

# How soon a problem should be dealt with, in words a newcomer understands, and the badge colour for it.
URGENCY = {
    "critical": ("Fix today", "destructive"),
    "high": ("Fix within a day", "warning"),
    "medium": ("Fix this week", "info"),
    "low": ("Minor", "secondary"),
}


def urgency_words(severity: str) -> str:
    return URGENCY.get(str(severity).lower(), (str(severity).capitalize(), ""))[0]


def badge(text: str, variant: str = "secondary") -> str:
    """A small rounded label. Variants: destructive, warning, info, success, secondary, outline."""
    return f'<span class="k-badge k-{variant}">{escape(str(text))}</span>'


def urgency_badge(severity: str) -> str:
    label, variant = URGENCY.get(str(severity).lower(), (str(severity).capitalize(), "secondary"))
    return badge(label, variant)


def field(label: str, value_html: str) -> str:
    """A label above a value, for the who / what / where blocks inside a card."""
    return f'<div class="k-field"><span>{escape(label)}</span><div>{value_html}</div></div>'


def table(headers: list[str], rows: list[list[str]], *, numeric: tuple[int, ...] = (), caption: str = "") -> str:
    """A shadcn-style table. Cells are HTML: escape plain text before passing it in."""
    head = "".join(f'<th class="{"k-num" if i in numeric else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"k-num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    cap = f'<p class="k-caption">{escape(caption)}</p>' if caption else ""
    return f'<div class="k-wrap"><div class="k-table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{cap}</div>'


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


def trend_html(trend_pp) -> str:
    words, direction = trend_words(trend_pp)
    return f'<span class="k-trend k-{direction}">{escape(words)}</span>'
