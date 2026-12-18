"""Settings that may need to change on site, read from FULL_CODE/configs/*.json.

    detector.json    thresholds, limits and repeat rule of the emerging-issue detector
    product.json     escalation rule, suggested cadence, trend flat band, incident window, brief limits
    classifier.json  text preparation switches and the staff-shorthand map (used only when the model is retrained)

A file with a missing key, an unknown key, a wrong type or an impossible value stops the program with a message that
names the file and the key. Set VOS_CONFIG_DIR to read another folder. The committed defaults reproduce the submission.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_DIR = Path(__file__).resolve().parent / "configs"
SEVERITIES = ("low", "medium", "high", "critical")


class ConfigError(ValueError):
    """A settings file is missing or wrong."""


def _num(lo: float, hi: float, whole: bool = False):
    def check(v: Any) -> str | None:
        if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)):
            return f"must be a {'whole ' if whole else ''}number"
        return None if lo <= v <= hi else f"must be between {lo} and {hi}"
    return check


def _one_of(*allowed):
    # compare types too: in Python 1 == True
    return lambda v: None if any(type(v) is type(a) and v == a for a in allowed) else f"must be one of {list(allowed)}"


def _text(v: Any) -> str | None:
    return None if isinstance(v, str) and v.strip() else "must be non-empty text"


def _severities(v: Any) -> str | None:
    ok = isinstance(v, list) and v and len(set(map(str, v))) == len(v) and all(x in SEVERITIES for x in v)
    return None if ok else f"must be a list of distinct values from {list(SEVERITIES)}"


def _text_map(v: Any) -> str | None:
    ok = isinstance(v, dict) and v and all(isinstance(a, str) and a.strip() and a == a.lower() and isinstance(b, str) and b.strip() for a, b in v.items())
    return None if ok else "must map lower-case shorthand to text"


_LAM = {"norm": _one_of("raw", "frate", "footfall", "smoothed", "expected"), "window": _num(1, 52, True), "guard": _num(0, 12, True),
        "prior_m": _num(0.001, 1e6), "chain": _one_of(None, "chain", "region", "both"), "min_week": _num(1, 52, True)}

def _corroboration(v: Any) -> str | None:
    if v is None:
        return None
    keys = {"staff_and_customer", "two_customer_channels"}
    ok = isinstance(v, dict) and set(v) == keys and all(type(x) in (int, float) and 1 <= x <= 10 for x in v.values())
    return None if ok else f"must be null or numbers from 1 to 10 for {sorted(keys)}"


SCHEMA: dict[str, dict] = {
    "detector": {
        "name": _text,
        "count_mode": _one_of("all", "actionable", "store_id_only"),
        "det": _one_of("hybrid"),
        "parts": [
            {"det": _one_of("ewma"), **_LAM, "alpha": _num(0.01, 1), "L": _num(0.1, 100)},
            {"det": _one_of("cusum"), **_LAM, "rho": _num(1.01, 100), "h": _num(0.1, 100)},
            {"det": _one_of("count"), "dist": _one_of("poisson"), **_LAM, "thr": _num(0.1, 100)},
        ],
        "min_week": _num(1, 52, True),
        "min_count": _num(1, 100, True),
        "corroboration": _corroboration,
        # official limits: at least 2 evidence records, at most 3 flags a week
        "select": {"k": _num(1, 3, True), "min_evidence": _num(2, 10, True), "suppress_weeks": _num(0, 52, True), "worsen": _num(1, 100)},
    },
    "product": {
        "escalation": {"severities": _severities, "require_actionable": _one_of(True, False),
                       "suggested_cadence": {s: _text for s in SEVERITIES}},
        "trend": {"flat_band_pp": _num(0, 100)},
        "incidents": {"window_days": _num(1, 60, True), "min_text_similarity": _num(0, 1)},
        "brief": {"top_issues": _num(1, 5, True), "quotes_per_issue": _num(1, 2, True), "max_page1_escalations": _num(1, 5, True)},
    },
    "classifier": {
        "transcripts": _one_of("full", "customer_only", "customer_double"),
        "expand_shorthand": _one_of(True, False),
        "shorthand": _text_map,
    },
}


def _check(value: Any, schema: Any, where: str) -> None:
    if callable(schema):
        problem = schema(value)
        if problem:
            raise ConfigError(f"{where} {problem}; found {value!r}")
    elif isinstance(schema, list):
        if not isinstance(value, list) or len(value) != len(schema):
            raise ConfigError(f"{where} must be a list of {len(schema)} items")
        for n, (v, s) in enumerate(zip(value, schema)):
            _check(v, s, f"{where}[{n}]")
    else:
        if not isinstance(value, dict):
            raise ConfigError(f"{where} must be a group of settings")
        missing, unknown = sorted(set(schema) - set(value)), sorted(set(value) - set(schema))
        if missing or unknown:
            raise ConfigError(f"{where}: missing {missing}, unknown {unknown}")
        for k, s in schema.items():
            _check(value[k], s, f"{where}.{k}")


def load_settings(name: str, folder: str | Path | None = None) -> dict[str, Any]:
    """Read and check one settings file."""
    d = Path(folder or os.environ.get("VOS_CONFIG_DIR") or DEFAULT_DIR)
    path = d / f"{name}.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"settings file not found: {path}") from None
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from None
    _check(value, SCHEMA[name], f"{path.name}")
    return value
