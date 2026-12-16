"""Feature helpers: non-destructive text normalisation + metadata features.

Only light normalisation is applied for the TF-IDF models: lower-casing, collapsing
3+ repeated letters ("soooo" -> "soo"), marking redacted spans, and separating emojis.
Negations, numbers, abbreviations (OOS, GRN, FEFO, frzr) and punctuation are kept.
Dates, feedback ids and raw store ids are never used as predictive features.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse

_REPEAT = re.compile(r"([a-z])\1{2,}")
_EMOJI = re.compile("([\U0001F300-\U0001FAFF\u2600-\u27BF])")
_REDACT = re.compile(r"\[redacted\]", re.I)


def clean_text(t: str) -> str:
    t = str(t).lower()
    t = _REDACT.sub(" redactedtoken ", t)
    t = _REPEAT.sub(r"\1\1", t)
    t = _EMOJI.sub(r" \1 ", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_for_dedup(t: str) -> str:
    """Aggressive normalisation used ONLY to detect duplicate / near-identical texts."""
    t = str(t).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\d+", "0", t)
    return re.sub(r"\s+", " ", t).strip()


def add_basic_columns(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    start = pd.Timestamp(calendar["week_start"].min())
    df["week"] = (df["created_at"].dt.normalize() - start).dt.days // 7 + 1
    df["text"] = df["text"].fillna("").astype(str)
    return df


CHANNELS = ["online_review", "in_app", "staff_shift_note", "call_centre_ticket"]


def metadata_matrix(df: pd.DataFrame) -> sparse.csr_matrix:
    """Channel one-hot, rating one-hot (+missing), length bins, store-known flags. ~20 columns, all in [0, 1]."""
    cols = []
    for c in CHANNELS:
        cols.append((df["channel"] == c).astype(float).to_numpy())
    r = pd.to_numeric(df["rating"], errors="coerce")
    for v in (1, 2, 3, 4, 5):
        cols.append((r == v).astype(float).to_numpy())
    cols.append(r.isna().astype(float).to_numpy())
    n = df["text"].str.split().str.len().fillna(0).to_numpy()
    for lo, hi in ((0, 4), (4, 8), (8, 15), (15, 30), (30, 60), (60, 10_000)):
        cols.append(((n >= lo) & (n < hi)).astype(float))
    sk = df["store_known"] if "store_known" in df else pd.Series(False, index=df.index)
    sid = df["store_id"].notna() if "store_id" in df else pd.Series(False, index=df.index)
    cols.append(sid.astype(float).to_numpy())
    cols.append(sk.astype(float).to_numpy())
    cols.append((sk & ~sid).astype(float).to_numpy())
    return sparse.csr_matrix(np.vstack(cols).T)


META_NAMES = ([f"ch={c}" for c in CHANNELS] + [f"rating={v}" for v in (1, 2, 3, 4, 5)] + ["rating_missing"]
              + [f"len_words_{a}_{b}" for a, b in ((0, 4), (4, 8), (8, 15), (15, 30), (30, 60), (60, 10_000))]
              + ["has_store_id", "store_known", "store_from_text"])
