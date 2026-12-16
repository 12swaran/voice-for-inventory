"""Deterministic one-page regional briefs in HTML and native vector PDF (with full escalation appendix)."""
from __future__ import annotations

import html
import re
import unicodedata
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .actions import recommend_action

MAX_PAGE1_ESCALATIONS = 3
A4_WIDTH = 595.28
A4_HEIGHT = 841.89
PDF_MARGIN = 26.0

# Exact AFM character widths (1/1000 pt) for Helvetica (ASCII 32..126) for reliable wrapping.
_HELV_WIDTHS: dict[str, int] = {
    ' ': 278, '!': 278, '"': 355, '#': 556, '$': 556, '%': 889, '&': 667, "'": 191,
    '(': 333, ')': 333, '*': 389, '+': 584, ',': 278, '-': 333, '.': 278, '/': 278,
    '0': 556, '1': 556, '2': 556, '3': 556, '4': 556, '5': 556, '6': 556, '7': 556,
    '8': 556, '9': 556, ':': 278, ';': 278, '<': 584, '=': 584, '>': 584, '?': 556,
    '@': 1015, 'A': 667, 'B': 667, 'C': 722, 'D': 722, 'E': 667, 'F': 611, 'G': 778,
    'H': 722, 'I': 278, 'J': 500, 'K': 667, 'L': 556, 'M': 833, 'N': 722, 'O': 778,
    'P': 667, 'Q': 778, 'R': 722, 'S': 667, 'T': 611, 'U': 722, 'V': 667, 'W': 944,
    'X': 667, 'Y': 667, 'Z': 611, '[': 278, '\\': 278, ']': 278, '^': 469, '_': 556,
    '`': 333, 'a': 556, 'b': 556, 'c': 500, 'd': 556, 'e': 556, 'f': 278, 'g': 556,
    'h': 556, 'i': 222, 'j': 222, 'k': 500, 'l': 222, 'm': 833, 'n': 556, 'o': 556,
    'p': 556, 'q': 556, 'r': 333, 's': 500, 't': 278, 'u': 556, 'v': 500, 'w': 722,
    'x': 500, 'y': 500, 'z': 500, '{': 334, '|': 260, '}': 334, '~': 584,
}

_UNICODE_MAP = {
    '\u00b7': '|', '\u2022': '-', '\u2013': '-', '\u2014': '-', '\u2018': "'", '\u2019': "'",
    '\u201c': '"', '\u201d': '"', '\u2026': '...', '\u00d7': 'x', '\u2265': '>=', '\u2264': '<=',
    '\u20b9': 'Rs.', '\u00a0': ' ', '\u2764': '[heart]', '\ufe0f': '', '\u200d': '',
    '👌': '[ok]', '👍': '[thumbs_up]', '👎': '[thumbs_down]', '📦': '[pkg]', '🔥': '[fire]',
    '😊': '[smile]', '😍': '[love]', '😐': '[neutral]', '😒': '[unamused]', '😞': '[sad]',
    '😠': '[angry]', '😡': '[angry]', '😢': '[cry]', '😤': '[frustrated]', '😱': '[shock]',
    '😳': '[flushed]', '🙄': '[eyeroll]', '🙏': '[please]', '🛒': '[cart]', '🤔': '[think]',
    '🤢': '[sick]', '🤬': '[furious]', '❤': '[heart]',
}


def _pdf_safe_text(val: Any) -> str:
    """Convert arbitrary feedback text into clean WinAnsi-safe ASCII for standard Type1 PDF fonts."""
    s = str(val if val is not None else '')
    s = re.sub(r'[\r\n\t]+', ' ', s)
    out: list[str] = []
    for ch in s:
        if ch in _UNICODE_MAP:
            out.append(_UNICODE_MAP[ch])
        elif 32 <= ord(ch) <= 126:
            out.append(ch)
        elif ord(ch) > 126:
            norm = unicodedata.normalize('NFKD', ch).encode('ascii', 'ignore').decode('ascii')
            if norm:
                out.append(norm)
            elif unicodedata.category(ch).startswith('So'):
                out.append('[emoji]')
    return re.sub(r'\s+', ' ', ''.join(out)).strip()


def _pdf_escape(text: str) -> str:
    return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')


def _text_width(text: str, size: float, bold: bool = False) -> float:
    scale = 1.05 if bold else 1.0
    total = sum(_HELV_WIDTHS.get(ch, 556) for ch in text)
    return total * (size / 1000.0) * scale


def _wrap_text(text: str, max_width: float, size: float, bold: bool = False, max_lines: int | None = None) -> list[str]:
    clean = _pdf_safe_text(text)
    if not clean:
        return ['']
    words = clean.split(' ')
    lines: list[str] = []
    cur = ''
    for w in words:
        cand = f'{cur} {w}'.strip() if cur else w
        if _text_width(cand, size, bold) <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                cur = w
            else:
                # Break an unusually long token cleanly by character width.
                chunk = ''
                for ch in w:
                    if _text_width(chunk + ch, size, bold) <= max_width:
                        chunk += ch
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = ch
                cur = chunk
            if max_lines is not None and len(lines) >= max_lines:
                break
    if cur and (max_lines is None or len(lines) < max_lines):
        lines.append(cur)
    if max_lines is not None and len(lines) == max_lines:
        consumed_words = sum(len(ln.split(' ')) for ln in lines)
        if consumed_words < len(words) and lines[-1]:
            last = lines[-1]
            while last and _text_width(last + '...', size, bold) > max_width:
                last = last[:-1].rstrip()
            lines[-1] = (last + '...') if last else '...'
    return lines or ['']


def _truncate_text(text: Any, max_chars: int = 220) -> str:
    s = re.sub(r'\s+', ' ', str(text or '')).strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars - 3].rsplit(' ', 1)[0]
    return (cut if len(cut) >= max_chars // 2 else s[:max_chars - 3]).rstrip() + '...'


class _PdfDoc:
    """Lightweight zero-dependency PDF 1.4 vector canvas with Helvetica / Helvetica-Bold fonts."""

    def __init__(self, title: str = 'Regional Brief'):
        self.title = _pdf_safe_text(title)
        self.pages: list[list[str]] = []
        self.cur: list[str] = []
        self.new_page()

    def new_page(self) -> None:
        if self.cur:
            self.pages.append(self.cur)
        self.cur = []

    def rect(self, x: float, y: float, w: float, h: float, fill_rgb: tuple[float, float, float] | None = None,
             stroke_rgb: tuple[float, float, float] | None = None, line_w: float = 0.6) -> None:
        ops = ['q']
        if fill_rgb is not None:
            ops.append(f'{fill_rgb[0]:.3f} {fill_rgb[1]:.3f} {fill_rgb[2]:.3f} rg')
        if stroke_rgb is not None:
            ops.append(f'{stroke_rgb[0]:.3f} {stroke_rgb[1]:.3f} {stroke_rgb[2]:.3f} RG {line_w:.2f} w')
        ops.append(f'{x:.2f} {y:.2f} {w:.2f} {h:.2f} re')
        if fill_rgb is not None and stroke_rgb is not None:
            ops.append('B')
        elif fill_rgb is not None:
            ops.append('f')
        else:
            ops.append('S')
        ops.append('Q')
        self.cur.append(' '.join(ops))

    def line(self, x1: float, y1: float, x2: float, y2: float,
             rgb: tuple[float, float, float] = (0.82, 0.86, 0.90), width: float = 0.5) -> None:
        self.cur.append(f'q {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} RG {width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S Q')

    def text(self, x: float, y: float, s: str, size: float = 8.5, bold: bool = False,
             rgb: tuple[float, float, float] = (0.08, 0.18, 0.25)) -> None:
        font = 'F2' if bold else 'F1'
        safe = _pdf_escape(_pdf_safe_text(s))
        self.cur.append(
            f'BT /{font} {size:.2f} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg '
            f'1 0 0 1 {x:.2f} {y:.2f} Tm ({safe}) Tj ET'
        )

    def wrapped_text(self, x: float, y: float, s: str, max_width: float, size: float = 8.0,
                     leading: float | None = None, bold: bool = False,
                     rgb: tuple[float, float, float] = (0.08, 0.18, 0.25),
                     max_lines: int | None = None) -> tuple[float, int]:
        step = leading if leading is not None else size * 1.25
        lines = _wrap_text(s, max_width, size, bold=bold, max_lines=max_lines)
        cur_y = y
        for ln in lines:
            self.text(x, cur_y, ln, size=size, bold=bold, rgb=rgb)
            cur_y -= step
        return cur_y, len(lines)

    def build(self) -> bytes:
        pages = [*self.pages, self.cur] if self.cur else list(self.pages)
        # Objects:
        # 1: Catalog, 2: Pages, 3: Helvetica (/F1), 4: Helvetica-Bold (/F2), 5: Info
        # For each page idx k (0..N-1): page_obj = 6 + 2*k, content_obj = 7 + 2*k
        objs: list[bytes] = []
        n_pages = len(pages)
        kids = ' '.join(f'{6 + 2 * k} 0 R' for k in range(n_pages))
        objs.append(b'<< /Type /Catalog /Pages 2 0 R >>')
        objs.append(f'<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>'.encode('ascii'))
        objs.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>')
        objs.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>')
        objs.append(f'<< /Title ({_pdf_escape(self.title)}) /Producer (VoiceOfStore-NativePDF) >>'.encode('latin-1', 'replace'))

        for k, ops in enumerate(pages):
            page_id = 6 + 2 * k
            cont_id = 7 + 2 * k
            stream_bytes = '\n'.join(ops).encode('latin-1', 'replace')
            comp = zlib.compress(stream_bytes, level=6)
            page_dict = (
                f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4_WIDTH:.2f} {A4_HEIGHT:.2f}] '
                f'/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {cont_id} 0 R >>'
            ).encode('ascii')
            cont_obj = (
                f'<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n'.encode('ascii')
                + comp
                + b'\nendstream'
            )
            objs.append(page_dict)
            objs.append(cont_obj)

        buf = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
        offsets = [0]
        for idx, body in enumerate(objs, start=1):
            offsets.append(len(buf))
            buf.extend(f'{idx} 0 obj\n'.encode('ascii'))
            buf.extend(body)
            buf.extend(b'\nendobj\n')
        xref_pos = len(buf)
        buf.extend(f'xref\n0 {len(objs) + 1}\n'.encode('ascii'))
        buf.extend(b'0000000000 65535 f \n')
        for off in offsets[1:]:
            buf.extend(f'{off:010d} 00000 n \n'.encode('ascii'))
        buf.extend(
            f'trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n'.encode('ascii')
        )
        return bytes(buf)


def sort_evidence_deterministic(df: pd.DataFrame, severity_rank: dict[str, int]) -> pd.DataFrame:
    """Sort feedback deterministically by severity, evidence eligibility, actionability, margin, time, and ID."""
    if df.empty:
        return df.copy()
    work = df.copy()
    work['_sev'] = work['severity'].map(severity_rank).fillna(0).astype(int)
    work['_ev'] = work['evidence_ok'].astype(int) if 'evidence_ok' in work else 1
    work['_act'] = pd.to_numeric(work['actionable'], errors='coerce').fillna(0).astype(int) if 'actionable' in work else 0
    work['_margin'] = pd.to_numeric(work['issue_margin'], errors='coerce').fillna(0.0) if 'issue_margin' in work else 0.0
    work['_ts'] = pd.to_datetime(work['created_at'], errors='coerce') if 'created_at' in work else pd.NaT
    work['_fid'] = work['feedback_id'].astype(str)
    sorted_df = work.sort_values(
        ['_sev', '_ev', '_act', '_margin', '_ts', '_fid'],
        ascending=[False, False, False, False, True, True],
        kind='mergesort',
    )
    return sorted_df.drop(columns=['_sev', '_ev', '_act', '_margin', '_ts', '_fid'])


def _affected_stores_for_group(g: pd.DataFrame) -> list[dict[str, Any]]:
    if 'store_id_resolved' not in g:
        return []
    sub = g[g['store_id_resolved'].notna()].copy()
    if sub.empty:
        return []
    sub['_sid'] = sub['store_id_resolved'].astype(str)
    sub['_sname'] = sub['store_name'].fillna(sub['_sid']).astype(str) if 'store_name' in sub else sub['_sid']
    counts = (
        sub.groupby(['_sid', '_sname'], as_index=False)
        .size()
        .rename(columns={'_sid': 'store_id', '_sname': 'store_name', 'size': 'count'})
        .sort_values(['count', 'store_name', 'store_id'], ascending=[False, True, True], kind='mergesort')
    )
    return counts.to_dict('records')


def _format_store_list(stores: list[dict[str, Any]], max_items: int | None = None) -> str:
    if not stores:
        return 'No resolved store attribution'
    shown = stores if max_items is None else stores[:max_items]
    parts = [f"{s['store_name']} ({s['store_id']}, {int(s['count'])})" for s in shown]
    if max_items is not None and len(stores) > max_items:
        parts.append(f"+{len(stores) - max_items} more")
    return '; '.join(parts)


def _match_week_flags(flags: pd.DataFrame | None, week_str: str, store_ids: set[str]) -> pd.DataFrame:
    if flags is None or flags.empty:
        return pd.DataFrame()
    work = flags.copy()
    if 'as_of_week_start' in work:
        wcol = pd.to_datetime(work['as_of_week_start'], errors='coerce').dt.strftime('%Y-%m-%d')
        work = work[wcol.eq(week_str)]
    if work.empty:
        return work
    if 'store_id' in work and store_ids:
        work = work[work['store_id'].astype(str).str.upper().isin(store_ids)]
    return work.copy()


def _norm_week_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    return pd.to_datetime(s, errors='coerce').dt.normalize()


def prepare_region_brief(
    master: pd.DataFrame,
    flags: pd.DataFrame | None,
    week: Any,
    region: str,
    *,
    summary_fn: Any = None,
    severity_rank: dict[str, int] | None = None,
    max_page1_escalations: int = MAX_PAGE1_ESCALATIONS,
    _week_totals: dict[str, int] | None = None,
    _region_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Assemble deterministic, complete data for a regional weekly brief and appendix."""
    sev_rank = severity_rank or {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}
    week_ts = pd.Timestamp(week).normalize()
    week_str = week_ts.strftime('%Y-%m-%d')
    week_end_ts = week_ts + pd.Timedelta(days=6)
    prev_ts = week_ts - pd.Timedelta(weeks=1)

    if _week_totals is not None:
        unresolved_week_total = _week_totals['unresolved']
        ambiguous_week_total = _week_totals['ambiguous']
        needs_review_week_total = _week_totals['needs_review']
        week_idx_fallback = _week_totals['week_index']
    else:
        ws_all = _norm_week_series(master['week_start'])
        week_all = master[ws_all.eq(week_ts)]
        unresolved_week_total = int(week_all['store_id_resolved'].isna().sum()) if 'store_id_resolved' in week_all else 0
        ambiguous_week_total = int(week_all['store_method'].eq('ambiguous').sum()) if 'store_method' in week_all else 0
        needs_review_week_total = int(pd.to_numeric(week_all['needs_review'], errors='coerce').fillna(0).sum()) if 'needs_review' in week_all else 0
        week_idx_fallback = int(week_all['week_index'].iloc[0]) if not week_all.empty and 'week_index' in week_all else 0

    region_data = _region_df if _region_df is not None else master[master['region'].eq(region)]
    ws_reg = _norm_week_series(region_data['week_start'])
    two_weeks = region_data[ws_reg.isin([week_ts, prev_ts])]
    cur = two_weeks[_norm_week_series(two_weeks['week_start']).eq(week_ts)]
    region_store_ids = set(region_data['store_id_resolved'].dropna().astype(str).str.upper().unique())
    fs = _match_week_flags(flags, week_str, region_store_ids)

    if summary_fn is None:
        from .backend import summary as summary_fn
    top_df = summary_fn(two_weeks, week_ts, flags=fs).head(5)

    op_cur = cur[cur['is_operational'].astype(bool)] if not cur.empty else cur
    top_concerns: list[dict[str, Any]] = []
    for rank, r in enumerate(top_df.to_dict('records'), start=1):
        code = r['issue_type_id']
        g = sort_evidence_deterministic(op_cur[op_cur['issue_type_id'].eq(code)], sev_rank)
        stores = _affected_stores_for_group(g)
        ev_ids = g['feedback_id'].astype(str).tolist()[:5]
        quotes = []
        for q in g.head(2).itertuples():
            sname = getattr(q, 'store_name', None)
            sid = getattr(q, 'store_id_resolved', None)
            store_lbl = f"{sname} ({sid})" if pd.notna(sname) and pd.notna(sid) else (str(sid) if pd.notna(sid) else 'Unresolved store')
            quotes.append({
                'feedback_id': str(q.feedback_id),
                'store_label': store_lbl,
                'channel': str(getattr(q, 'channel', '')),
                'severity': str(q.severity),
                'text': str(q.text),
            })
        top_concerns.append({
            'rank': rank,
            'issue_type_id': code,
            'issue_type': r['issue_type'],
            'owner_function': r['owner_function'],
            'complaints': int(r['complaints']),
            'exposure': int(r.get('exposure', len(cur))),
            'rate_pct': float(r['rate_pct']) if pd.notna(r['rate_pct']) else None,
            'trend_pp': float(r['trend_pp']) if pd.notna(r['trend_pp']) else None,
            'severity': r['severity'],
            'priority': float(r['priority']),
            'actionable_count': int(r.get('actionable_count', g['actionable'].sum() if len(g) else 0)),
            'evidence_count': int(r.get('evidence_count', g['evidence_ok'].sum() if 'evidence_ok' in g else len(g))),
            'emerging_alerts': int(r.get('emerging_alerts', 0)),
            'affected_stores_count': len(stores),
            'affected_stores': stores,
            'affected_stores_text': _format_store_list(stores, max_items=6),
            'affected_stores_full': _format_store_list(stores, max_items=None),
            'evidence_ids': ev_ids,
            'quotes': quotes,
            'recommended_action': r['recommended_action'],
        })

    # Enrich emerging alerts deterministically.
    store_name_map = (
        region_data[['store_id_resolved', 'store_name']]
        .dropna()
        .drop_duplicates()
        .set_index('store_id_resolved')['store_name']
        .to_dict()
        if not region_data.empty else {}
    )
    issue_meta = (
        master[['issue_type_id', 'issue_type', 'owner_function']]
        .dropna(subset=['issue_type_id'])
        .drop_duplicates('issue_type_id')
        .set_index('issue_type_id')
        .to_dict('index')
        if not master.empty else {}
    )
    cur_by_id = cur.set_index('feedback_id') if not cur.empty else pd.DataFrame()
    alerts_list: list[dict[str, Any]] = []
    if not fs.empty:
        fs_work = fs.copy()
        if 'ranking_score' not in fs_work:
            fs_work['ranking_score'] = pd.to_numeric(fs_work.get('confidence', 0.0), errors='coerce').fillna(0.0)
        if 'store_name' not in fs_work:
            fs_work['store_name'] = fs_work['store_id'].map(store_name_map).fillna(fs_work['store_id'])
        fs_work = fs_work.sort_values(['ranking_score', 'store_name', 'issue_type_id'], ascending=[False, True, True], kind='mergesort')
        for a in fs_work.to_dict('records'):
            ev_raw = str(a.get('evidence_feedback_ids', '') or '')
            ev_ids = [x.strip() for x in ev_raw.split(';') if x.strip()]
            im = issue_meta.get(a['issue_type_id'], {})
            observed = a.get('observed')
            if pd.isna(observed) or observed is None:
                observed = len(ev_ids)
            expected = a.get('expected')
            expected_val = float(expected) if pd.notna(expected) and expected is not None else None
            obs_val = float(observed)
            ratio = (obs_val / expected_val) if (expected_val is not None and expected_val > 0) else None
            quote_text = ''
            quote_id = ''
            for eid in ev_ids:
                if eid in cur_by_id.index:
                    row_ev = cur_by_id.loc[eid]
                    if isinstance(row_ev, pd.DataFrame):
                        row_ev = row_ev.iloc[0]
                    quote_id = eid
                    quote_text = str(row_ev.get('text', ''))
                    break
            alerts_list.append({
                'store_id': str(a['store_id']),
                'store_name': str(a.get('store_name') or store_name_map.get(a['store_id'], a['store_id'])),
                'issue_type_id': str(a['issue_type_id']),
                'issue_type': str(im.get('issue_type', a['issue_type_id'])),
                'owner_function': str(im.get('owner_function', 'Store Ops')),
                'observed': obs_val,
                'expected': expected_val,
                'uplift_ratio': ratio,
                'signals': str(a.get('signals') or 'H_final'),
                'ranking_score': float(a.get('ranking_score', 0.0)),
                'confidence': float(a.get('confidence', 0.0)) if pd.notna(a.get('confidence')) else 0.0,
                'evidence_ids': ev_ids,
                'evidence_quote_id': quote_id,
                'evidence_quote': quote_text,
                'recommended_action': recommend_action({
                    'issue_type_id': a['issue_type_id'],
                    'owner_function': im.get('owner_function'),
                    'severity': 'high',
                }),
            })

    # Immediate individual escalations: all critical + high-severity records in region/week.
    esc_df = cur[cur['severity'].isin(['critical', 'high'])].copy() if not cur.empty else cur.copy()
    esc_df = sort_evidence_deterministic(esc_df, sev_rank)
    all_escalations: list[dict[str, Any]] = []
    for r in esc_df.itertuples():
        sname = getattr(r, 'store_name', None)
        sid = getattr(r, 'store_id_resolved', None)
        store_lbl = f"{sname} ({sid})" if pd.notna(sname) and pd.notna(sid) else (str(sid) if pd.notna(sid) else 'Unresolved')
        rec_dict = {
            'feedback_id': str(r.feedback_id),
            'created_at': pd.Timestamp(r.created_at).strftime('%Y-%m-%d %H:%M') if pd.notna(r.created_at) else '',
            'store_id': str(sid) if pd.notna(sid) else '',
            'store_name': str(sname) if pd.notna(sname) else 'Unresolved',
            'store_label': store_lbl,
            'channel': str(getattr(r, 'channel', '')),
            'issue_type_id': str(r.issue_type_id),
            'issue_type': str(getattr(r, 'issue_type', r.issue_type_id)),
            'severity': str(r.severity),
            'actionable': int(r.actionable) if pd.notna(r.actionable) else 0,
            'owner_function': str(getattr(r, 'owner_function', '')),
            'text': str(r.text),
            'recommended_action': recommend_action({
                'issue_type_id': r.issue_type_id,
                'owner_function': getattr(r, 'owner_function', None),
                'severity': r.severity,
            }),
        }
        all_escalations.append(rec_dict)

    critical_count = sum(1 for e in all_escalations if e['severity'] == 'critical')
    high_count = sum(1 for e in all_escalations if e['severity'] == 'high')
    page1_escalations = all_escalations[:max_page1_escalations]
    needs_appendix = len(all_escalations) > len(page1_escalations)
    shown_ids = {e['feedback_id'] for e in page1_escalations}
    rem_crit = sum(1 for e in all_escalations if e['severity'] == 'critical' and e['feedback_id'] not in shown_ids)
    rem_high = sum(1 for e in all_escalations if e['severity'] == 'high' and e['feedback_id'] not in shown_ids)

    week_idx = int(cur['week_index'].iloc[0]) if not cur.empty and 'week_index' in cur else week_idx_fallback

    return {
        'region': str(region),
        'week_start': week_str,
        'week_end': week_end_ts.strftime('%Y-%m-%d'),
        'week_label': f"{week_ts:%d %b %Y} - {week_end_ts:%d %b %Y}",
        'week_index': week_idx,
        'kpis': {
            'total_feedback': len(cur),
            'operational_complaints': int(len(op_cur)),
            'complaint_rate_pct': (100.0 * len(op_cur) / len(cur)) if len(cur) else None,
            'actionable': int(cur['actionable'].sum()) if not cur.empty else 0,
            'critical': critical_count,
            'high': high_count,
            'high_or_critical': critical_count + high_count,
            'emerging_alerts': len(alerts_list),
            'affected_stores': int(op_cur['store_id_resolved'].dropna().nunique()) if not op_cur.empty else 0,
            'needs_review_region': int(pd.to_numeric(cur['needs_review'], errors='coerce').fillna(0).sum()) if not cur.empty and 'needs_review' in cur else 0,
            'fuzzy_store_region': int(cur['store_method'].eq('text_fuzzy').sum()) if not cur.empty and 'store_method' in cur else 0,
            'unresolved_week_total': unresolved_week_total,
            'ambiguous_week_total': ambiguous_week_total,
            'needs_review_week_total': needs_review_week_total,
        },
        'top_concerns': top_concerns,
        'emerging_alerts': alerts_list,
        'page1_escalations': page1_escalations,
        'all_escalations': all_escalations,
        'needs_appendix': needs_appendix,
        'truncated_critical': rem_crit,
        'truncated_high': rem_high,
        'truncated_total': len(all_escalations) - len(page1_escalations),
    }


def render_brief_html(brief: dict[str, Any]) -> str:
    """Render a complete one-page regional brief HTML document, plus Page 2+ escalation appendix if truncated."""
    esc = lambda x: html.escape(str(x if x is not None else ''))
    k = brief['kpis']
    rate_str = f"{k['complaint_rate_pct']:.1f}%" if k['complaint_rate_pct'] is not None else 'N/A'

    css = (
        "body{font:11.5px/1.38 system-ui,-apple-system,sans-serif;color:#152d40;max-width:1020px;margin:20px auto;padding:0 12px}"
        ".hdr{border-bottom:2px solid #087e80;padding-bottom:6px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:flex-end}"
        "h1{color:#087e80;font-size:18px;margin:0}h2{font-size:13px;color:#0f3947;margin:10px 0 4px;border-bottom:1px solid #d9e2ec;padding-bottom:2px}"
        ".sub{font-size:11px;color:#486581}.kpi-bar{display:flex;flex-wrap:wrap;gap:8px;background:#f0f4f8;padding:6px 8px;border-radius:4px;font-size:10.5px;margin-bottom:6px}"
        ".kpi{background:#fff;border:1px solid #d9e2ec;border-radius:3px;padding:3px 7px}.uncert{background:#fffbeb;border:1px solid #f6e05e;padding:4px 8px;border-radius:3px;font-size:10px;margin-bottom:6px}"
        "section.concern{border-top:1px solid #e2e8f0;padding:5px 0}section.concern:first-of-type{border-top:none}"
        ".meta{font-size:10.5px;color:#334e68}.quotes{margin:3px 0;padding-left:8px;border-left:2px solid #9fb3c8;font-size:10.5px}"
        ".act{font-size:10px;color:#0b525b}.alert-box{background:#fff5f5;border-left:3px solid #c53030;padding:4px 8px;margin:4px 0;font-size:10.5px}"
        ".esc-item{border-left:3px solid #b91c1c;padding:3px 7px;margin:3px 0;font-size:10.5px;background:#fffafa}"
        ".esc-high{border-left-color:#b45309;background:#fffdf7}"
        ".badge{display:inline-block;padding:1px 4px;border-radius:2px;font-size:9.5px;font-weight:700;color:#fff;background:#486581}"
        ".badge-critical{background:#b91c1c}.badge-high{background:#b45309}.badge-medium{background:#2b6cb0}.badge-low{background:#627d98}"
        "footer{margin-top:8px;padding-top:5px;border-top:1px solid #cbd5e1;color:#486581;font-size:9.5px}"
        ".appendix{page-break-before:always;margin-top:20px}"
        "table.app-tbl{width:100%;border-collapse:collapse;font-size:9.5px;margin-top:6px}"
        "table.app-tbl th,table.app-tbl td{border:1px solid #cbd5e1;padding:3px 5px;text-align:left;vertical-align:top}"
        "table.app-tbl th{background:#f0f4f8;color:#102a43}"
        "@media print{@page{size:A4;margin:8mm}body{font-size:8.6px;line-height:1.25;max-width:none;margin:0;padding:0}"
        "h1{font-size:13px}h2{font-size:10px;margin:6px 0 3px}section.concern,.alert-box,.esc-item{break-inside:avoid}}"
    )

    parts = [
        f"<!doctype html><meta charset='utf-8'><title>Voice of Store - {esc(brief['region'])} ({esc(brief['week_start'])})</title><style>{css}</style>",
        "<div class='page-one'>",
        f"<div class='hdr'><div><h1>Voice of Store · {esc(brief['region'])}</h1><div class='sub'>Week {brief['week_index']} · {esc(brief['week_label'])} (Monday-Sunday)</div></div>"
        f"<div class='sub'>One-Page Regional Brief</div></div>",
        "<div class='kpi-bar'>"
        f"<span class='kpi'><b>Feedback (exposure):</b> {k['total_feedback']}</span>"
        f"<span class='kpi'><b>Operational:</b> {k['operational_complaints']} ({esc(rate_str)})</span>"
        f"<span class='kpi'><b>Actionable:</b> {k['actionable']}</span>"
        f"<span class='kpi'><b>Critical / High:</b> {k['critical']} / {k['high']}</span>"
        f"<span class='kpi'><b>Affected stores:</b> {k['affected_stores']}</span>"
        f"<span class='kpi'><b>Emerging alerts:</b> {k['emerging_alerts']}</span>"
        "</div>",
        "<div class='uncert'>"
        f"<b>Uncertainty &amp; attribution totals:</b> {k['needs_review_region']} regional uncertain classifications (needs_review); "
        f"{k['fuzzy_store_region']} fuzzy store matches; <b>{k['unresolved_week_total']} chain-wide unresolved-store records</b> "
        f"({k['ambiguous_week_total']} ambiguous) in Week {brief['week_index']} excluded from regional attribution."
        "</div>",
        "<h2>Top five operational concerns (management priority)</h2>",
    ]

    if not brief['top_concerns']:
        parts.append("<p>No operational complaints observed in this region this week.</p>")
    for c in brief['top_concerns']:
        trend = 'Unavailable' if c['trend_pp'] is None else f"{c['trend_pp']:+.1f} pp"
        rate_c = f"{c['rate_pct']:.1f}%" if c['rate_pct'] is not None else 'N/A'
        sev_cls = f"badge-{c['severity']}" if c['severity'] in {'critical', 'high', 'medium', 'low'} else 'badge'
        em_tag = f" · <span class='badge badge-critical'>EMERGING ({c['emerging_alerts']})</span>" if c['emerging_alerts'] else ''
        parts.append(
            f"<section class='concern'>"
            f"<div><b>#{c['rank']} {esc(c['issue_type_id'])} · {esc(c['issue_type'])}</b> "
            f"<span class='badge {sev_cls}'>{esc(c['severity'].upper())}</span>{em_tag} · "
            f"<b>Owner:</b> {esc(c['owner_function'])} · Priority {c['priority']:.1f}</div>"
            f"<div class='meta'>{c['complaints']} complaints ({rate_c} of {c['exposure']} regional feedback) · "
            f"Actionable {c['actionable_count']}/{c['complaints']} · Valid evidence {c['evidence_count']} · Trend {trend}</div>"
            f"<div class='meta'><b>Affected stores ({c['affected_stores_count']}):</b> {esc(c['affected_stores_text'])}</div>"
            f"<div class='quotes'>"
            + ''.join(
                f"<div><b>[{esc(q['feedback_id'])} | {esc(q['store_label'])} | {esc(q['channel'])} | {esc(q['severity'])}]</b> "
                f"{esc(_truncate_text(q['text'], 185))}</div>"
                for q in c['quotes']
            )
            + "</div>"
            f"<div class='act'><b>Evidence IDs:</b> {esc('; '.join(c['evidence_ids']))} · <b>Action:</b> {esc(c['recommended_action'])}</div>"
            "</section>"
        )

    parts.append("<h2>Emerging intelligence (frozen H_final)</h2>")
    if not brief['emerging_alerts']:
        parts.append("<p class='meta'>No selected statistical alerts in this region this week.</p>")
    else:
        for a in brief['emerging_alerts']:
            exp_str = f"{a['expected']:.2f}" if a['expected'] is not None else 'N/A'
            ratio_str = f" ({a['uplift_ratio']:.1f}x)" if a['uplift_ratio'] is not None else ''
            q_snip = (
                f"<br><b>Sample evidence [{esc(a['evidence_quote_id'])}]:</b> {esc(_truncate_text(a['evidence_quote'], 150))}"
                if a['evidence_quote'] else ''
            )
            parts.append(
                f"<div class='alert-box'><b>{esc(a['store_name'])} ({esc(a['store_id'])}) · {esc(a['issue_type_id'])} {esc(a['issue_type'])}</b> · "
                f"Owner: {esc(a['owner_function'])}<br>"
                f"<b>Actual vs Expected:</b> {a['observed']:.0f} observed vs {exp_str} expected{ratio_str} · "
                f"<b>Signals:</b> {esc(a['signals'])} · Score {a['ranking_score']:.2f} (conf {a['confidence']:.3f})<br>"
                f"<b>Evidence IDs:</b> {esc('; '.join(a['evidence_ids']))}{q_snip}<br>"
                f"<b>Action:</b> {esc(a['recommended_action'])}</div>"
            )

    parts.append(
        f"<h2>Immediate individual escalations ({k['critical']} critical, {k['high']} high-severity)</h2>"
    )
    if not brief['page1_escalations']:
        parts.append("<p class='meta'>No critical or high-severity complaints in this region this week.</p>")
    else:
        for e in brief['page1_escalations']:
            cls = 'esc-item' if e['severity'] == 'critical' else 'esc-item esc-high'
            bcls = f"badge-{e['severity']}"
            parts.append(
                f"<div class='{cls}'><span class='badge {bcls}'>{esc(e['severity'].upper())}</span> "
                f"<b>{esc(e['feedback_id'])}</b> · {esc(e['store_label'])} · {esc(e['owner_function'])} · "
                f"{esc(e['issue_type_id'])} ({esc(e['channel'])}): {esc(_truncate_text(e['text'], 165))} "
                f"<span class='act'>[{esc(e['recommended_action'])}]</span></div>"
            )
        if brief['needs_appendix']:
            parts.append(
                f"<p class='meta'><b>Print truncation notice:</b> {brief['truncated_total']} additional immediate escalations "
                f"({brief['truncated_critical']} critical, {brief['truncated_high']} high) are listed in full in the "
                f"<b>Full Escalation Appendix (Page 2+)</b>.</p>"
            )

    parts.append(
        "<footer>Language tags and fuzzy store resolutions are heuristic estimates. Unresolved/ambiguous stores are excluded from regional attribution; "
        "consult Needs Review. Feedback is unverified; proposed actions have not been executed. Complaint rates are feedback-exposure normalised, not footfall rates.</footer>"
        "</div>"
    )

    if brief['needs_appendix']:
        crit_rows = [e for e in brief['all_escalations'] if e['severity'] == 'critical']
        high_rows = [e for e in brief['all_escalations'] if e['severity'] == 'high']
        parts.append(
            "<div class='appendix'>"
            f"<h1>Full Escalation Appendix · {esc(brief['region'])}</h1>"
            f"<div class='sub'>Week {brief['week_index']} · {esc(brief['week_label'])} · "
            f"Total {len(brief['all_escalations'])} escalations ({len(crit_rows)} critical, {len(high_rows)} high)</div>"
        )
        if crit_rows:
            parts.append(f"<h2>All critical escalations ({len(crit_rows)})</h2><table class='app-tbl'><thead><tr>"
                         "<th>Feedback ID</th><th>Store</th><th>Issue &amp; Owner</th><th>Channel / Time</th><th>Full Feedback &amp; Proposed Action</th>"
                         "</tr></thead><tbody>")
            for e in crit_rows:
                parts.append(
                    f"<tr><td><b>{esc(e['feedback_id'])}</b><br><span class='badge badge-critical'>CRITICAL</span></td>"
                    f"<td>{esc(e['store_label'])}</td>"
                    f"<td>{esc(e['issue_type_id'])} · {esc(e['issue_type'])}<br><b>{esc(e['owner_function'])}</b></td>"
                    f"<td>{esc(e['channel'])}<br>{esc(e['created_at'])}</td>"
                    f"<td>{esc(e['text'])}<br><span class='act'><b>Action:</b> {esc(e['recommended_action'])}</span></td></tr>"
                )
            parts.append("</tbody></table>")
        if high_rows:
            parts.append(f"<h2>All high-severity escalations ({len(high_rows)})</h2><table class='app-tbl'><thead><tr>"
                         "<th>Feedback ID</th><th>Store</th><th>Issue &amp; Owner</th><th>Act.</th><th>Feedback &amp; Proposed Action</th>"
                         "</tr></thead><tbody>")
            for e in high_rows:
                parts.append(
                    f"<tr><td><b>{esc(e['feedback_id'])}</b><br><span class='badge badge-high'>HIGH</span></td>"
                    f"<td>{esc(e['store_label'])}</td>"
                    f"<td>{esc(e['issue_type_id'])} · {esc(e['issue_type'])}<br><b>{esc(e['owner_function'])}</b></td>"
                    f"<td>{'Yes' if e['actionable'] else 'No'}</td>"
                    f"<td>{esc(_truncate_text(e['text'], 240))}<br><span class='act'>{esc(e['recommended_action'])}</span></td></tr>"
                )
            parts.append("</tbody></table>")
        parts.append("</div>")

    return ''.join(parts)


def render_brief_pdf(brief: dict[str, Any]) -> bytes:
    """Render a native A4 vector PDF: strictly one-page brief on Page 1, plus Appendix on Page 2+ if truncated."""
    doc = _PdfDoc(title=f"Voice of Store - {brief['region']} ({brief['week_start']})")
    W = A4_WIDTH - 2 * PDF_MARGIN
    x0 = PDF_MARGIN
    k = brief['kpis']

    TEAL = (0.031, 0.494, 0.502)
    DARK = (0.082, 0.176, 0.251)
    MUTED = (0.30, 0.39, 0.48)
    BG_LIGHT = (0.94, 0.96, 0.98)
    BG_WARN = (1.00, 0.98, 0.91)
    BG_ALERT = (1.00, 0.96, 0.96)
    RED = (0.725, 0.110, 0.110)
    AMBER = (0.706, 0.325, 0.035)
    WHITE = (1.0, 1.0, 1.0)

    # ---- Page 1 Header Banner ----
    y = A4_HEIGHT - PDF_MARGIN
    doc.rect(x0, y - 30, W, 30, fill_rgb=TEAL)
    doc.text(x0 + 8, y - 13, f"Voice of Store | {brief['region']} Weekly Regional Brief", size=12.0, bold=True, rgb=WHITE)
    doc.text(x0 + 8, y - 24, f"Week {brief['week_index']}: {brief['week_label']} (Mon-Sun) | Saffron Retail Group", size=7.8, rgb=WHITE)
    doc.text(x0 + W - 92, y - 13, "ONE-PAGE BRIEF", size=8.0, bold=True, rgb=WHITE)
    y -= 35

    # ---- KPI + Uncertainty strip ----
    rate_str = f"{k['complaint_rate_pct']:.1f}%" if k['complaint_rate_pct'] is not None else 'N/A'
    doc.rect(x0, y - 18, W, 18, fill_rgb=BG_LIGHT, stroke_rgb=(0.85, 0.89, 0.93))
    kpi_line = (
        f"Feedback: {k['total_feedback']} | Operational: {k['operational_complaints']} ({rate_str}) | "
        f"Actionable: {k['actionable']} | Critical/High: {k['critical']}/{k['high']} | "
        f"Stores: {k['affected_stores']} | Emerging Alerts: {k['emerging_alerts']}"
    )
    doc.text(x0 + 6, y - 12, kpi_line, size=7.5, bold=True, rgb=DARK)
    y -= 21

    doc.rect(x0, y - 18, W, 18, fill_rgb=BG_WARN, stroke_rgb=(0.93, 0.82, 0.45))
    unc_line = (
        f"Uncertainty & Unresolved: {k['needs_review_region']} regional needs_review | {k['fuzzy_store_region']} fuzzy stores | "
        f"{k['unresolved_week_total']} chain-wide unresolved-store records ({k['ambiguous_week_total']} ambiguous) excluded from regional view"
    )
    doc.text(x0 + 6, y - 12, unc_line, size=6.9, rgb=DARK)
    y -= 24

    # Footer reserve on Page 1 so content never touches footer.
    footer_y = PDF_MARGIN + 22
    esc_reserve = 82.0
    alert_reserve = 52.0 if brief['emerging_alerts'] else 26.0

    # ---- Top 5 Operational Concerns ----
    doc.text(x0, y, "TOP FIVE OPERATIONAL CONCERNS (MANAGEMENT PRIORITY)", size=8.5, bold=True, rgb=TEAL)
    y -= 4
    doc.line(x0, y, x0 + W, y, rgb=TEAL, width=0.8)
    y -= 10

    if not brief['top_concerns']:
        doc.text(x0, y, "No operational complaints observed in this region this week.", size=7.5, rgb=MUTED)
        y -= 14
    else:
        n_con = len(brief['top_concerns'])
        for idx_c, c in enumerate(brief['top_concerns']):
            min_needed_after = footer_y + esc_reserve + alert_reserve + (n_con - idx_c - 1) * 44
            if y - 46 < min_needed_after:
                break
            trend = 'Unavailable' if c['trend_pp'] is None else f"{c['trend_pp']:+.1f} pp"
            rate_c = f"{c['rate_pct']:.1f}%" if c['rate_pct'] is not None else 'N/A'
            em = f" [EMERGING x{c['emerging_alerts']}]" if c['emerging_alerts'] else ''
            title_c = f"#{c['rank']} {c['issue_type_id']} {c['issue_type']} | {c['severity'].upper()}{em} | Owner: {c['owner_function']} | Prio {c['priority']:.1f}"
            sev_color = RED if c['severity'] == 'critical' else (AMBER if c['severity'] == 'high' else DARK)
            y, _ = doc.wrapped_text(x0, y, title_c, W, size=7.5, leading=9.2, bold=True, rgb=sev_color, max_lines=1)
            meta_c = (
                f"Vol: {c['complaints']} ({rate_c} of {c['exposure']}) | Act: {c['actionable_count']}/{c['complaints']} | "
                f"Valid Ev: {c['evidence_count']} | Trend: {trend} | Stores ({c['affected_stores_count']}): {c['affected_stores_text']}"
            )
            y, _ = doc.wrapped_text(x0 + 6, y, meta_c, W - 6, size=6.8, leading=8.4, rgb=MUTED, max_lines=2)
            for q in c['quotes'][:2]:
                if y - 16 < min_needed_after:
                    break
                q_line = f"[{q['feedback_id']} | {q['store_label']} | {q['channel']}] {_truncate_text(q['text'], 135)}"
                y, _ = doc.wrapped_text(x0 + 8, y, q_line, W - 8, size=6.7, leading=8.2, rgb=DARK, max_lines=2)
            ev_act = f"Evidence IDs: {'; '.join(c['evidence_ids'])} | Action: {c['recommended_action']}"
            y, _ = doc.wrapped_text(x0 + 6, y, ev_act, W - 6, size=6.6, leading=8.0, rgb=TEAL, max_lines=2)
            doc.line(x0, y + 3, x0 + W, y + 3, rgb=(0.90, 0.93, 0.95), width=0.4)
            y -= 5

    # ---- Emerging Intelligence ----
    doc.text(x0, y, "EMERGING INTELLIGENCE (FROZEN H_FINAL)", size=8.5, bold=True, rgb=TEAL)
    y -= 4
    doc.line(x0, y, x0 + W, y, rgb=TEAL, width=0.8)
    y -= 9
    if not brief['emerging_alerts']:
        doc.text(x0, y, "No selected statistical alerts in this region this week.", size=7.2, rgb=MUTED)
        y -= 12
    else:
        for a in brief['emerging_alerts'][:3]:
            if y < footer_y + esc_reserve:
                break
            exp_str = f"{a['expected']:.2f}" if a['expected'] is not None else 'N/A'
            ratio_str = f" ({a['uplift_ratio']:.1f}x)" if a['uplift_ratio'] is not None else ''
            box_h = 31 if a['evidence_quote'] else 22
            doc.rect(x0, y - box_h + 7, W, box_h, fill_rgb=BG_ALERT, stroke_rgb=(0.92, 0.72, 0.72))
            hdr_a = (
                f"{a['store_name']} ({a['store_id']}) | {a['issue_type_id']} {a['issue_type']} | "
                f"Obs {a['observed']:.0f} vs Exp {exp_str}{ratio_str} | Signals: {a['signals']} | Score {a['ranking_score']:.2f}"
            )
            y, _ = doc.wrapped_text(x0 + 5, y, hdr_a, W - 10, size=7.0, leading=8.5, bold=True, rgb=RED, max_lines=1)
            ev_a = f"Owner: {a['owner_function']} | Evidence: {'; '.join(a['evidence_ids'][:6])}"
            y, _ = doc.wrapped_text(x0 + 5, y, ev_a, W - 10, size=6.6, leading=8.0, rgb=DARK, max_lines=1)
            if a['evidence_quote']:
                q_a = f"Quote [{a['evidence_quote_id']}]: {_truncate_text(a['evidence_quote'], 125)}"
                y, _ = doc.wrapped_text(x0 + 5, y, q_a, W - 10, size=6.5, leading=7.8, rgb=MUTED, max_lines=1)
            y -= 5

    # ---- Immediate Individual Escalations ----
    doc.text(x0, y, f"IMMEDIATE INDIVIDUAL ESCALATIONS ({k['critical']} CRITICAL, {k['high']} HIGH)", size=8.5, bold=True, rgb=TEAL)
    y -= 4
    doc.line(x0, y, x0 + W, y, rgb=TEAL, width=0.8)
    y -= 9

    shown_count = 0
    if not brief['page1_escalations']:
        doc.text(x0, y, "No critical or high-severity complaints in this region this week.", size=7.2, rgb=MUTED)
        y -= 12
    else:
        for e in brief['page1_escalations']:
            if y - 18 < footer_y + 12:
                break
            col = RED if e['severity'] == 'critical' else AMBER
            esc_line = (
                f"[{e['severity'].upper()}] {e['feedback_id']} | {e['store_label']} | {e['owner_function']} | "
                f"{e['issue_type_id']} ({e['channel']}): {_truncate_text(e['text'], 135)}"
            )
            y, _ = doc.wrapped_text(x0, y, esc_line, W, size=6.8, leading=8.2, bold=False, rgb=col, max_lines=2)
            shown_count += 1

    force_appendix = brief['needs_appendix'] or (shown_count < len(brief['all_escalations']))
    if force_appendix:
        rem = len(brief['all_escalations']) - shown_count
        notice = f"Truncated for 1-page print layout: {rem} additional immediate escalation(s) appear in full in Appendix (Page 2+)."
        if y >= footer_y + 6:
            doc.text(x0, y, notice, size=6.8, bold=True, rgb=RED)

    # ---- Page 1 Footer ----
    doc.line(x0, footer_y + 6, x0 + W, footer_y + 6, rgb=(0.80, 0.85, 0.90), width=0.5)
    footer_txt = (
        "Language tags & fuzzy store matches are heuristic. Unresolved stores are excluded from regional attribution (see Needs Review). "
        "Feedback is unverified; actions are proposed, not executed. Rates are feedback-exposure normalised, not footfall rates. Page 1"
    )
    doc.wrapped_text(x0, footer_y - 2, footer_txt, W, size=6.2, leading=7.5, rgb=MUTED, max_lines=2)

    # ---- Page 2+ Full Escalation Appendix ----
    if force_appendix:
        page_num = 2
        def start_appendix_page() -> float:
            doc.new_page()
            top_y = A4_HEIGHT - PDF_MARGIN
            doc.rect(x0, top_y - 24, W, 24, fill_rgb=DARK)
            doc.text(x0 + 8, top_y - 11, f"Full Escalation Appendix | {brief['region']} | Week {brief['week_index']} ({brief['week_label']})", size=10.0, bold=True, rgb=WHITE)
            doc.text(x0 + 8, top_y - 20, f"Total immediate escalations: {len(brief['all_escalations'])} ({k['critical']} critical, {k['high']} high-severity)", size=7.2, rgb=WHITE)
            doc.text(x0 + W - 45, top_y - 11, f"Page {page_num}", size=8.0, bold=True, rgb=WHITE)
            return top_y - 34

        y = start_appendix_page()
        for sev_group, label, color in [('critical', 'CRITICAL ESCALATIONS (COMPLETE LIST)', RED), ('high', 'HIGH-SEVERITY ESCALATIONS (COMPLETE LIST)', AMBER)]:
            rows = [e for e in brief['all_escalations'] if e['severity'] == sev_group]
            if not rows:
                continue
            if y < PDF_MARGIN + 40:
                page_num += 1
                y = start_appendix_page()
            doc.text(x0, y, f"{label} ({len(rows)})", size=8.5, bold=True, rgb=color)
            y -= 4
            doc.line(x0, y, x0 + W, y, rgb=color, width=0.8)
            y -= 10
            for idx_e, e in enumerate(rows, start=1):
                max_q_lines = 4 if sev_group == 'critical' else 2
                needed = 24 + max_q_lines * 8.5
                if y - needed < PDF_MARGIN + 12:
                    page_num += 1
                    y = start_appendix_page()
                    doc.text(x0, y, f"{label} (continued)", size=8.0, bold=True, rgb=color)
                    y -= 11
                hdr_e = (
                    f"{idx_e}. [{e['severity'].upper()}] {e['feedback_id']} | {e['store_label']} | "
                    f"{e['issue_type_id']} {e['issue_type']} | Owner: {e['owner_function']} | "
                    f"Act: {'Yes' if e['actionable'] else 'No'} | {e['channel']} | {e['created_at']}"
                )
                y, _ = doc.wrapped_text(x0, y, hdr_e, W, size=7.2, leading=8.6, bold=True, rgb=DARK, max_lines=2)
                txt_e = e['text'] if sev_group == 'critical' else _truncate_text(e['text'], 240)
                y, _ = doc.wrapped_text(x0 + 8, y, txt_e, W - 8, size=6.9, leading=8.3, rgb=DARK, max_lines=max_q_lines)
                y, _ = doc.wrapped_text(x0 + 8, y, f"Action: {e['recommended_action']}", W - 8, size=6.6, leading=8.0, rgb=TEAL, max_lines=2)
                doc.line(x0, y + 3, x0 + W, y + 3, rgb=(0.90, 0.93, 0.95), width=0.4)
                y -= 5

    return doc.build()


def generate_reports(
    master: pd.DataFrame,
    flags: pd.DataFrame | None,
    out: str | Path,
    *,
    summary_fn: Any = None,
    severity_rank: dict[str, int] | None = None,
    write_html: bool = True,
    write_pdf: bool = True,
) -> dict[str, int]:
    """Generate deterministic HTML and native PDF regional briefs for every (week, region)."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_count = 0
    pdf_count = 0
    appendix_count = 0

    weeks = sorted(_norm_week_series(master['week_start']).unique())
    regions = sorted(master['region'].dropna().unique())
    ws_all = _norm_week_series(master['week_start'])
    region_frames = {r: master[master['region'].eq(r)] for r in regions}
    week_totals_map: dict[pd.Timestamp, dict[str, int]] = {}
    for w_ts, w_df in master.groupby(ws_all):
        week_totals_map[pd.Timestamp(w_ts).normalize()] = {
            'unresolved': int(w_df['store_id_resolved'].isna().sum()) if 'store_id_resolved' in w_df else 0,
            'ambiguous': int(w_df['store_method'].eq('ambiguous').sum()) if 'store_method' in w_df else 0,
            'needs_review': int(pd.to_numeric(w_df['needs_review'], errors='coerce').fillna(0).sum()) if 'needs_review' in w_df else 0,
            'week_index': int(w_df['week_index'].iloc[0]) if 'week_index' in w_df and not w_df.empty else 0,
        }

    for week in weeks:
        w_ts = pd.Timestamp(week).normalize()
        w_str = w_ts.strftime('%Y-%m-%d')
        w_tot = week_totals_map.get(w_ts)
        for region in regions:
            brief = prepare_region_brief(
                master,
                flags,
                w_ts,
                region,
                summary_fn=summary_fn,
                severity_rank=severity_rank,
                _week_totals=w_tot,
                _region_df=region_frames[region],
            )
            stem = f'{w_str}_{region}'
            if write_html:
                (out_dir / f'{stem}.html').write_text(render_brief_html(brief), encoding='utf-8')
                html_count += 1
            if write_pdf:
                (out_dir / f'{stem}.pdf').write_bytes(render_brief_pdf(brief))
                pdf_count += 1
            if brief['needs_appendix']:
                appendix_count += 1
    return {'html_count': html_count, 'pdf_count': pdf_count, 'appendix_count': appendix_count}
