"""One way to read `created_at`, shared by the detector, the classifier and the build.

The official format has no time zone and means Indian time. If a file carries offsets (2026-05-11T10:00:00+05:30 or ...Z),
each time is converted to Indian time and the offset is dropped, so weeks still start on Monday 00:00 in India.
"""
from __future__ import annotations

from datetime import timedelta, timezone

import pandas as pd

INDIA = timezone(timedelta(hours=5, minutes=30))     # no daylight saving, so no time-zone database is needed


def _one(value, errors: str):
    try:
        t = pd.Timestamp(value)
    except ValueError:
        if errors == "coerce":
            return pd.NaT
        raise
    return t if t is pd.NaT or t.tzinfo is None else t.tz_convert(INDIA).tz_localize(None)


def local_time(values: pd.Series, errors: str = "raise") -> pd.Series:
    """Parse timestamps to Indian local time without a time zone."""
    try:
        t = pd.to_datetime(values)
    except ValueError:              # a bad value, or a mix of rows with and without an offset
        return pd.to_datetime(pd.Series([_one(v, errors) for v in values], index=values.index, dtype="datetime64[ns]"))
    return t if t.dt.tz is None else t.dt.tz_convert(INDIA).dt.tz_localize(None)
