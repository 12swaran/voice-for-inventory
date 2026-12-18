"""Management analytics, validation, exposure-normalised rollups and reporting, separate from frozen H_final."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from dataset_contract import is_public_pack
from emerging.config import FINAL_CONFIG
from timestamps import local_time
from emerging.cube import build_cube
from emerging.data import load_refs, enrich
from emerging.engine import load_classifier
from emerging.registry import LamCache, THRESH_KEY, run_config, score_config
from emerging.select import cite_evidence
from emerging.evidence import EvidenceChecker

from .actions import recommend_action
from .escalation import CHAIN_WIDE, is_escalated, is_serious
from .explain import detector_trace
from .incidents import assign_incidents, incident_counts, incident_table
from .reports import generate_reports, sort_evidence_deterministic

SEVERITY = {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}
ALLOWED_CHANNELS = {'online_review', 'in_app', 'staff_shift_note', 'call_centre_ticket'}
ISSUE_DIMS = {
    'issue_type_id', 'issue_type', 'issue_type_name', 'owner_function',
    'severity', 'policy_floor', 'actionable', 'is_operational',
    'is_actionable_category', 'needs_review',
}


def _audit_entry(scope: str, code: str, message: str, *, severity: str = 'error',
                 count: int = 1, sample_ids: list[Any] | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {'scope': scope, 'code': code, 'severity': severity, 'count': int(count), 'message': message}
    if sample_ids:
        entry['sample_ids'] = [str(x) for x in sample_ids[:10]]
    return entry


def _fail_or_record(errors: list[dict[str, Any]], strict: bool, scope: str, code: str, message: str,
                    *, count: int = 1, sample_ids: list[Any] | None = None) -> None:
    if strict:
        raise ValueError(message)
    errors.append(_audit_entry(scope, code, message, severity='fatal', count=count, sample_ids=sample_ids))


def validate_refs(refs: dict, *, strict: bool = True) -> dict[str, Any]:
    """Validate store_master, issue_taxonomy and week_calendar schemas without mutating inputs."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    checks = {'store_master': False, 'taxonomy': False, 'calendar': False}

    for key in ('store_master', 'taxonomy', 'calendar'):
        if key not in refs or not isinstance(refs[key], pd.DataFrame):
            _fail_or_record(errors, strict, key, 'missing_table', f'Missing reference table: {key}')
            return {'schema_checks': checks, 'errors': errors, 'warnings': warnings}

    # ---- store_master ----
    sm = refs['store_master']
    sm_req = {'store_id', 'store_name', 'region', 'city', 'format', 'size_sqft', 'avg_weekly_footfall'}
    sm_miss = sm_req - set(sm.columns)
    if sm_miss:
        _fail_or_record(errors, strict, 'store_master', 'missing_columns', f'Missing store_master columns: {sorted(sm_miss)}')
    else:
        sid_str = sm['store_id'].fillna('').astype(str).str.strip()
        if sid_str.eq('').any() or sid_str.str.upper().duplicated().any():
            bad_ids = sid_str[sid_str.eq('') | sid_str.str.upper().duplicated()].tolist()
            _fail_or_record(errors, strict, 'store_master', 'invalid_or_duplicate_store_id',
                            'Missing or duplicate store_id in store_master', count=len(bad_ids), sample_ids=bad_ids)
        else:
            checks['store_master'] = True
        for col in ('store_name', 'region', 'city', 'format'):
            n_blank = int(sm[col].fillna('').astype(str).str.strip().eq('').sum())
            if n_blank:
                errors.append(_audit_entry('store_master', f'blank_{col}', f'{n_blank} store_master row(s) missing {col}', count=n_blank))
        for col in ('size_sqft', 'avg_weekly_footfall'):
            num = pd.to_numeric(sm[col], errors='coerce')
            bad_num = sm.loc[num.isna() | (num <= 0), 'store_id'].tolist()
            if bad_num:
                errors.append(_audit_entry('store_master', f'non_positive_{col}',
                                           f'{len(bad_num)} store(s) have non-positive/invalid {col}',
                                           count=len(bad_num), sample_ids=bad_num))
        if 'opened_date' in sm.columns:
            bad_dt = sm.loc[pd.to_datetime(sm['opened_date'], errors='coerce').isna(), 'store_id'].tolist()
            if bad_dt:
                errors.append(_audit_entry('store_master', 'invalid_opened_date',
                                           f'{len(bad_dt)} store(s) have invalid opened_date', count=len(bad_dt), sample_ids=bad_dt))
        no_loc = sm.loc[sm['store_name'].fillna('').astype(str).str.split(' ', n=2).str.len() < 3, 'store_id'].tolist()
        if no_loc:
            warnings.append(_audit_entry('store_master', 'missing_locality_token',
                                         f'{len(no_loc)} store_name(s) lack third locality token',
                                         severity='warning', count=len(no_loc), sample_ids=no_loc))

    # ---- issue_taxonomy ----
    tax = refs['taxonomy']
    tax_req = {'issue_type_id', 'issue_type', 'owner_function', 'policy_severity_floor', 'is_actionable_category'}
    tax_miss = tax_req - set(tax.columns)
    if tax_miss:
        _fail_or_record(errors, strict, 'taxonomy', 'missing_columns', f'Missing taxonomy columns: {sorted(tax_miss)}')
    else:
        tid = tax['issue_type_id'].fillna('').astype(str).str.strip()
        if tid.eq('').any() or tid.duplicated().any():
            _fail_or_record(errors, strict, 'taxonomy', 'invalid_or_duplicate_issue_type_id',
                            'Missing or duplicate issue_type_id in taxonomy')
        elif not tax['policy_severity_floor'].isin(SEVERITY).all():
            bad_floors = tax.loc[~tax['policy_severity_floor'].isin(SEVERITY), 'issue_type_id'].tolist()
            _fail_or_record(errors, strict, 'taxonomy', 'invalid_severity_floor',
                            f'Invalid policy_severity_floor in taxonomy: {bad_floors}', count=len(bad_floors), sample_ids=bad_floors)
        elif not pd.to_numeric(tax['is_actionable_category'], errors='coerce').isin([0, 1]).all():
            _fail_or_record(errors, strict, 'taxonomy', 'invalid_actionable_category',
                            'is_actionable_category must be 0 or 1 in taxonomy')
        else:
            checks['taxonomy'] = True
        for col in ('issue_type', 'owner_function'):
            n_blank = int(tax[col].fillna('').astype(str).str.strip().eq('').sum())
            if n_blank:
                errors.append(_audit_entry('taxonomy', f'blank_{col}', f'{n_blank} taxonomy row(s) missing {col}', count=n_blank))

    # ---- week_calendar ----
    cal = refs['calendar']
    cal_req = {'week_index', 'week_start', 'week_end'}
    cal_miss = cal_req - set(cal.columns)
    if cal_miss:
        _fail_or_record(errors, strict, 'calendar', 'missing_columns', f'Missing week_calendar columns: {sorted(cal_miss)}')
    else:
        widx = pd.to_numeric(cal['week_index'], errors='coerce')
        ws = pd.to_datetime(cal['week_start'], errors='coerce')
        we = pd.to_datetime(cal['week_end'], errors='coerce')
        if widx.isna().any() or widx.duplicated().any():
            _fail_or_record(errors, strict, 'calendar', 'invalid_week_index', 'Missing or duplicate week_index in week_calendar')
        elif ws.isna().any() or we.isna().any():
            _fail_or_record(errors, strict, 'calendar', 'invalid_calendar_dates', 'Unparseable week_start/week_end in week_calendar')
        else:
            checks['calendar'] = True
            bad_span = cal.loc[(we - ws).dt.days != 6, 'week_index'].tolist()
            if bad_span:
                errors.append(_audit_entry('calendar', 'non_7day_week', f'Calendar week_index {bad_span} does not span Mon-Sun (6 days)',
                                           count=len(bad_span), sample_ids=bad_span))
            non_monday = cal.loc[ws.dt.day_of_week != 0, 'week_index'].tolist()
            if non_monday:
                errors.append(_audit_entry('calendar', 'non_monday_start', f'Calendar week_start not Monday for week_index {non_monday}',
                                           count=len(non_monday), sample_ids=non_monday))
            ordered = ws.sort_values().reset_index(drop=True)
            if len(ordered) > 1 and not (ordered.diff().dropna().dt.days == 7).all():
                errors.append(_audit_entry('calendar', 'calendar_gap_or_overlap', 'week_calendar has non-contiguous 7-day intervals'))

    return {'schema_checks': checks, 'errors': errors, 'warnings': warnings}


def validate(fb: pd.DataFrame, refs: dict, *, strict: bool = True) -> dict[str, Any]:
    """Validate feedback and reference CSV schemas plus store/calendar joins without mutating original data."""
    ref_audit = validate_refs(refs, strict=strict)
    errors = list(ref_audit['errors'])
    warnings = list(ref_audit['warnings'])
    schema_checks = dict(ref_audit['schema_checks'], feedback=False)

    required = {'feedback_id', 'created_at', 'store_id', 'text', 'channel', 'rating'}
    missing = required - set(fb.columns)
    if missing:
        _fail_or_record(errors, strict, 'feedback', 'missing_columns', f'Missing feedback columns: {sorted(missing)}')
        return {
            'rows': len(fb), 'empty_text': 0, 'missing_rating': 0, 'missing_store': 0, 'invalid_store': 0,
            'out_of_calendar': 0, 'invalid_channel': 0, 'invalid_rating': 0,
            'schema_checks': schema_checks, 'join_checks': {}, 'errors': errors, 'warnings': warnings,
            'original_data_preserved': True,
        }

    fid = fb['feedback_id'].fillna('').astype(str).str.strip()
    if fb['feedback_id'].isna().any() or fid.eq('').any() or fid.duplicated().any():
        bad_fids = fid[fb['feedback_id'].isna() | fid.eq('') | fid.duplicated()].tolist()
        _fail_or_record(errors, strict, 'feedback', 'invalid_or_duplicate_feedback_id',
                        'Missing or duplicate feedback IDs', count=len(bad_fids), sample_ids=bad_fids)

    parsed_dates = local_time(fb['created_at'], errors='coerce')
    if parsed_dates.isna().any():
        bad_dt_ids = fb.loc[parsed_dates.isna(), 'feedback_id'].tolist()
        _fail_or_record(errors, strict, 'feedback', 'invalid_created_at',
                        'Invalid feedback dates', count=len(bad_dt_ids), sample_ids=bad_dt_ids)

    if strict or not any(e['scope'] == 'feedback' and e['severity'] == 'fatal' for e in errors):
        schema_checks['feedback'] = True

    empty_text = int(fb['text'].fillna('').astype(str).str.strip().eq('').sum())
    if empty_text:
        errors.append(_audit_entry('feedback', 'empty_text', f'{empty_text} record(s) have empty text',
                                   count=empty_text, sample_ids=fb.loc[fb['text'].fillna('').astype(str).str.strip().eq(''), 'feedback_id'].tolist()))

    chan = fb['channel'].fillna('').astype(str).str.strip()
    bad_chan_mask = ~chan.isin(ALLOWED_CHANNELS)
    invalid_channel = int(bad_chan_mask.sum())
    if invalid_channel:
        errors.append(_audit_entry('feedback', 'invalid_channel',
                                   f'{invalid_channel} record(s) have unknown channel values',
                                   count=invalid_channel, sample_ids=fb.loc[bad_chan_mask, 'feedback_id'].tolist()))

    missing_rating = int(fb['rating'].isna().sum())
    rating_num = pd.to_numeric(fb['rating'], errors='coerce')
    bad_rating_mask = fb['rating'].notna() & (rating_num.isna() | (rating_num < 1) | (rating_num > 5))
    invalid_rating = int(bad_rating_mask.sum())
    if invalid_rating:
        errors.append(_audit_entry('feedback', 'invalid_rating',
                                   f'{invalid_rating} record(s) have rating outside [1, 5]',
                                   count=invalid_rating, sample_ids=fb.loc[bad_rating_mask, 'feedback_id'].tolist()))

    # Store join check without altering original fb['store_id'].
    raw_sid = fb['store_id']
    sid_nonempty = raw_sid.notna() & raw_sid.astype(str).str.strip().ne('')
    missing_store = int((~sid_nonempty).sum())
    invalid_store = 0
    if 'store_master' in refs and 'store_id' in refs['store_master'].columns:
        valid_upper = set(refs['store_master']['store_id'].dropna().astype(str).str.strip().str.upper())
        bad_store_mask = sid_nonempty & ~raw_sid.astype(str).str.strip().str.upper().isin(valid_upper)
        invalid_store = int(bad_store_mask.sum())
        if invalid_store:
            errors.append(_audit_entry('store_join', 'invalid_store_id',
                                       f'{invalid_store} record(s) cite store_id absent from store_master',
                                       count=invalid_store, sample_ids=fb.loc[bad_store_mask, 'feedback_id'].tolist()))
    if missing_store:
        warnings.append(_audit_entry('store_join', 'missing_store_id',
                                     f'{missing_store} record(s) omit store_id (expected for online/app channels)',
                                     severity='warning', count=missing_store))

    # Calendar join check without altering original fb['created_at'].
    out_of_calendar = 0
    if 'calendar' in refs and {'week_start', 'week_end'}.issubset(refs['calendar'].columns):
        cal = refs['calendar']
        ws = pd.to_datetime(cal['week_start'], errors='coerce').dt.normalize()
        we = pd.to_datetime(cal['week_end'], errors='coerce').dt.normalize()
        valid_cal = ws.notna() & we.notna()
        if valid_cal.any() and parsed_dates.notna().any():
            day = parsed_dates.dt.normalize()
            in_any_week = pd.Series(False, index=fb.index)
            for s_dt, e_dt in zip(ws[valid_cal], we[valid_cal]):
                in_any_week |= (day >= s_dt) & (day <= e_dt)
            out_mask = parsed_dates.notna() & ~in_any_week
            out_of_calendar = int(out_mask.sum())
            if out_of_calendar:
                errors.append(_audit_entry('calendar_join', 'created_at_outside_calendar',
                                           f'{out_of_calendar} record(s) fall outside week_calendar coverage',
                                           count=out_of_calendar, sample_ids=fb.loc[out_mask, 'feedback_id'].tolist()))

    join_checks = {
        'store_id_join_ok': invalid_store == 0,
        'calendar_join_ok': out_of_calendar == 0,
        'explicit_store_coverage_pct': round(100.0 * (len(fb) - missing_store) / len(fb), 2) if len(fb) else 0.0,
    }
    return {
        'rows': int(len(fb)),
        'empty_text': empty_text,
        'missing_rating': missing_rating,
        'missing_store': missing_store,
        'invalid_store': invalid_store,
        'out_of_calendar': out_of_calendar,
        'invalid_channel': invalid_channel,
        'invalid_rating': invalid_rating,
        'schema_checks': schema_checks,
        'join_checks': join_checks,
        'errors': errors,
        'warnings': warnings,
        'original_data_preserved': True,
    }


def validate_labels(labels: pd.DataFrame, fb: pd.DataFrame, refs: dict) -> dict[str, Any]:
    """Audit training labels schema and joins to feedback.csv and issue_taxonomy.csv."""
    errors: list[dict[str, Any]] = []
    req = {'feedback_id', 'issue_type_id', 'severity', 'actionable'}
    miss = req - set(labels.columns)
    if miss:
        errors.append(_audit_entry('labels', 'missing_columns', f'Missing label columns: {sorted(miss)}'))
        return {'rows': len(labels), 'errors': errors, 'ok': False}
    dup = int(labels['feedback_id'].duplicated().sum())
    if dup:
        errors.append(_audit_entry('labels', 'duplicate_feedback_id', f'{dup} duplicate feedback_id in labels', count=dup))
    missing_fb = int((~labels['feedback_id'].isin(set(fb['feedback_id']))).sum())
    if missing_fb:
        errors.append(_audit_entry('labels_join', 'missing_feedback', f'{missing_fb} label IDs missing from feedback.csv', count=missing_fb))
    valid_it = set(refs['taxonomy']['issue_type_id'])
    bad_it = int((~labels['issue_type_id'].isin(valid_it)).sum())
    if bad_it:
        errors.append(_audit_entry('labels_join', 'unknown_issue_type', f'{bad_it} labels cite unknown issue_type_id', count=bad_it))
    bad_sev = int((~labels['severity'].isin(SEVERITY)).sum())
    if bad_sev:
        errors.append(_audit_entry('labels', 'invalid_severity', f'{bad_sev} labels have invalid severity', count=bad_sev))
    bad_act = int((~pd.to_numeric(labels['actionable'], errors='coerce').isin([0, 1])).sum())
    if bad_act:
        errors.append(_audit_entry('labels', 'invalid_actionable', f'{bad_act} labels have invalid actionable flag', count=bad_act))
    return {'rows': int(len(labels)), 'errors': errors, 'ok': len(errors) == 0}


def validate_enriched(fb: pd.DataFrame, pred: pd.DataFrame, master: pd.DataFrame, refs: dict) -> dict[str, Any]:
    """Audit enriched master dataset for 1:1 original data preservation and taxonomy/store/calendar joins."""
    errors: list[dict[str, Any]] = []
    if len(master) != len(fb) or set(master['feedback_id']) != set(fb['feedback_id']):
        errors.append(_audit_entry('enriched', 'row_preservation_failed',
                                   f'Expected {len(fb)} unique rows, got {len(master)}'))
    else:
        fb_i = fb.set_index('feedback_id')
        m_i = master.set_index('feedback_id').loc[fb_i.index]
        if not m_i['text'].fillna('').astype(str).equals(fb_i['text'].fillna('').astype(str)):
            errors.append(_audit_entry('enriched', 'text_mutated', 'Original text column changed during enrichment'))
        raw_col = 'store_id_original_raw' if 'store_id_original_raw' in m_i else 'store_id_original'
        if not m_i[raw_col].fillna('').astype(str).equals(fb_i['store_id'].fillna('').astype(str)):
            errors.append(_audit_entry('enriched', 'store_id_mutated', 'Original store_id changed during enrichment'))

    unmatched_tax = int(master['issue_type'].isna().sum() | master['owner_function'].isna().sum())
    if unmatched_tax:
        errors.append(_audit_entry('taxonomy_join', 'unmatched_taxonomy',
                                   f'{unmatched_tax} record(s) failed taxonomy join', count=unmatched_tax))

    cal_idx_set = set(pd.to_numeric(refs['calendar']['week_index'], errors='coerce').dropna().astype(int))
    unmatched_cal = int((~master['week_index'].isin(cal_idx_set)).sum())
    if unmatched_cal:
        errors.append(_audit_entry('calendar_join', 'unmatched_calendar_week',
                                   f'{unmatched_cal} record(s) map outside week_calendar', count=unmatched_cal))

    resolved_mask = master['store_id_resolved'].notna()
    unmatched_store = int((resolved_mask & (master['store_name'].isna() | master['region'].isna())).sum())
    if unmatched_store:
        errors.append(_audit_entry('store_join', 'unmatched_resolved_store',
                                   f'{unmatched_store} resolved record(s) failed store_master join', count=unmatched_store))

    sev_rank = master['severity'].map(SEVERITY)
    floor_rank = master['policy_floor'].map(SEVERITY)
    below_floor = int((sev_rank < floor_rank).sum())
    if below_floor:
        errors.append(_audit_entry('policy', 'below_severity_floor', f'{below_floor} record(s) violate policy severity floor', count=below_floor))

    ni_mask = ~master['is_operational'].astype(bool)
    ni_bad = int((ni_mask & (master['severity'].ne('low') | master['actionable'].ne(0))).sum())
    if ni_bad:
        errors.append(_audit_entry('policy', 'invalid_non_issue_label', f'{ni_bad} NI* record(s) marked actionable or >low', count=ni_bad))

    return {
        'rows': int(len(master)),
        'unmatched_taxonomy': unmatched_tax,
        'unmatched_calendar': unmatched_cal,
        'unmatched_store': unmatched_store,
        'below_severity_floor': below_floor,
        'unresolved_store_rows': int(master['store_id_resolved'].isna().sum()),
        'errors': errors,
        'ok': len(errors) == 0,
    }


def action(row: Any) -> str:
    """Return proposed category-specific investigation step without marking any action executed."""
    return recommend_action(row)


def _normalize_dims(dimensions: str | Sequence[str]) -> list[str]:
    if isinstance(dimensions, str):
        return [dimensions]
    return list(dimensions)


def _footfall_exposure(master: pd.DataFrame, ctx_dims: list[str]) -> pd.DataFrame | float:
    """Compute observed footfall exposure (never fabricating zero-exposure weeks)."""
    req_cols = {'store_id_resolved', 'week_start', 'avg_weekly_footfall'}
    if not req_cols.issubset(master.columns):
        return np.nan if not ctx_dims else pd.DataFrame(columns=[*ctx_dims, 'footfall_exposure'])
    sub = master[master['store_id_resolved'].notna() & pd.to_numeric(master['avg_weekly_footfall'], errors='coerce').gt(0)].copy()
    if sub.empty:
        return np.nan if not ctx_dims else pd.DataFrame(columns=[*ctx_dims, 'footfall_exposure'])
    sub['_ff'] = pd.to_numeric(sub['avg_weekly_footfall'], errors='coerce')
    dedup_cols = list(dict.fromkeys([*ctx_dims, 'store_id_resolved', 'week_start']))
    unique_sw = sub.drop_duplicates(subset=dedup_cols)
    if not ctx_dims:
        return float(unique_sw['_ff'].sum())
    return (
        unique_sw.groupby(ctx_dims, dropna=False)['_ff']
        .sum()
        .reset_index()
        .rename(columns={'_ff': 'footfall_exposure'})
    )


def aggregate(
    master: pd.DataFrame,
    dimensions: str | Sequence[str],
    *,
    exposure_by: Sequence[str] | None = None,
    include_footfall: bool = True,
) -> pd.DataFrame:
    """Reusable exposure-normalised rollups across arbitrary dimensions. No fabricated zero exposure."""
    dims = _normalize_dims(dimensions)
    missing = [d for d in dims if d not in master.columns]
    if missing:
        raise ValueError(f'Unknown aggregation dimension(s): {missing}')
    if exposure_by is not None:
        exp_dims = list(exposure_by)
        missing_exp = [d for d in exp_dims if d not in master.columns]
        if missing_exp:
            raise ValueError(f'Unknown exposure_by dimension(s): {missing_exp}')
    else:
        exp_dims = [d for d in dims if d not in ISSUE_DIMS]

    if master.empty:
        cols = [*dims, 'total_feedback', 'exposure_feedback', 'operational_complaints', 'actionable',
                'critical', 'high_or_critical', 'affected_stores', 'distinct_evidence',
                'citable_evidence', 'channels', 'complaint_rate_pct', 'actionable_rate_pct',
                'high_or_critical_rate_pct']
        if include_footfall:
            cols.extend(['footfall_exposure', 'complaints_per_10k_footfall'])
        return pd.DataFrame(columns=cols)

    work = master.copy()
    work['_op'] = work['is_operational'].astype(int)
    work['_act'] = pd.to_numeric(work['actionable'], errors='coerce').fillna(0).astype(int)
    work['_crit'] = work['severity'].eq('critical').astype(int)
    work['_hc'] = work['severity'].isin(['high', 'critical']).astype(int)
    work['_cit'] = work['evidence_ok'].astype(int) if 'evidence_ok' in work.columns else 0

    if not dims:
        row = {
            'total_feedback': int(len(work)),
            'exposure_feedback': int(len(work)),
            'operational_complaints': int(work['_op'].sum()),
            'actionable': int(work['_act'].sum()),
            'critical': int(work['_crit'].sum()),
            'high_or_critical': int(work['_hc'].sum()),
            'affected_stores': int(work['store_id_resolved'].dropna().nunique()),
            'distinct_evidence': int(work['feedback_id'].nunique()),
            'citable_evidence': int(work['_cit'].sum()),
            'channels': int(work['channel'].nunique()),
        }
        out = pd.DataFrame([row])
    else:
        out = (
            work.groupby(dims, dropna=False)
            .agg(
                total_feedback=('feedback_id', 'size'),
                operational_complaints=('_op', 'sum'),
                actionable=('_act', 'sum'),
                critical=('_crit', 'sum'),
                high_or_critical=('_hc', 'sum'),
                affected_stores=('store_id_resolved', 'nunique'),
                distinct_evidence=('feedback_id', 'nunique'),
                citable_evidence=('_cit', 'sum'),
                channels=('channel', 'nunique'),
            )
            .reset_index()
        )
        if not exp_dims:
            out['exposure_feedback'] = int(len(work))
        elif exp_dims == dims:
            out['exposure_feedback'] = out['total_feedback']
        else:
            exp_df = work.groupby(exp_dims, dropna=False).size().reset_index(name='exposure_feedback')
            out = out.merge(exp_df, on=exp_dims, how='left')

    denom = out['exposure_feedback'].astype(float).where(out['exposure_feedback'] > 0, np.nan)
    out['complaint_rate_pct'] = 100.0 * out['operational_complaints'] / denom
    out['actionable_rate_pct'] = 100.0 * out['actionable'] / denom
    out['high_or_critical_rate_pct'] = 100.0 * out['high_or_critical'] / denom

    if include_footfall:
        ff = _footfall_exposure(work, exp_dims)
        if not exp_dims:
            out['footfall_exposure'] = ff
        elif isinstance(ff, pd.DataFrame):
            out = out.merge(ff, on=exp_dims, how='left')
        else:
            out['footfall_exposure'] = np.nan
        ff_denom = pd.to_numeric(out['footfall_exposure'], errors='coerce').where(
            pd.to_numeric(out['footfall_exposure'], errors='coerce') > 0, np.nan
        )
        out['complaints_per_10k_footfall'] = 10000.0 * out['operational_complaints'] / ff_denom

    return out


def _norm_week(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    return pd.to_datetime(s, errors='coerce').dt.normalize()


def rate_comparison(
    master: pd.DataFrame,
    week: Any,
    dimensions: str | Sequence[str],
    *,
    prev_weeks: int = 1,
    operational_only: bool = False,
) -> pd.DataFrame:
    """Compare week vs prior week exposure-normalised complaint rates; missing exposure yields NaN."""
    dims = _normalize_dims(dimensions)
    week_ts = pd.Timestamp(week).normalize()
    prev_ts = week_ts - pd.Timedelta(weeks=prev_weeks)
    ws = _norm_week(master['week_start'])
    cur_all = master[ws.eq(week_ts)]
    prev_all = master[ws.eq(prev_ts)]

    cur_agg = aggregate(cur_all, dims)
    if operational_only and 'is_operational' in cur_agg.columns:
        cur_agg = cur_agg[cur_agg['is_operational'].astype(bool)].copy()
    if cur_agg.empty:
        return cur_agg

    exp_dims = [d for d in dims if d not in ISSUE_DIMS]
    if prev_all.empty:
        cur_agg['prev_complaints'] = np.nan
        cur_agg['prev_exposure_feedback'] = 0
        cur_agg['prev_rate_pct'] = np.nan
        cur_agg['trend_pp'] = np.nan
        return cur_agg

    prev_agg = aggregate(prev_all, dims)[[*dims, 'operational_complaints', 'complaint_rate_pct']].rename(
        columns={'operational_complaints': 'prev_complaints', 'complaint_rate_pct': 'prev_rate_pct'}
    )
    out = cur_agg.merge(prev_agg, on=dims, how='left') if dims else pd.concat(
        [cur_agg.reset_index(drop=True), prev_agg.reset_index(drop=True)], axis=1
    )

    if not exp_dims:
        out['prev_exposure_feedback'] = int(len(prev_all))
    else:
        prev_exp = prev_all.groupby(exp_dims, dropna=False).size().reset_index(name='prev_exposure_feedback')
        out = out.merge(prev_exp, on=exp_dims, how='left')
        out['prev_exposure_feedback'] = out['prev_exposure_feedback'].fillna(0).astype(int)

    has_prev_exp = out['prev_exposure_feedback'] > 0
    out.loc[has_prev_exp, 'prev_complaints'] = out.loc[has_prev_exp, 'prev_complaints'].fillna(0)
    out.loc[has_prev_exp, 'prev_rate_pct'] = out.loc[has_prev_exp, 'prev_rate_pct'].fillna(0.0)
    out.loc[~has_prev_exp, 'prev_rate_pct'] = np.nan
    out['trend_pp'] = np.where(has_prev_exp, out['complaint_rate_pct'] - out['prev_rate_pct'], np.nan)
    return out


def compute_priority(
    *,
    max_severity: str,
    mean_severity_rank: float,
    actionable_frac: float,
    complaints: int,
    rate_pct: float,
    trend_pp: float,
    affected_stores: int,
    emerging_alerts: int,
    evidence_count: int,
) -> float:
    """Compute bounded management priority (<=95 extra points) so severity bands strictly dominate.

    Considers: severity (base + intensity), actionability, volume, complaint rate, positive rate trend,
    affected stores, emerging alert status, and evidence-eligible count, without altering frozen H_final.
    """
    sev_base = 100.0 * SEVERITY[max_severity]
    sev_mix = 10.0 * max(0.0, min(1.0, (mean_severity_rank - 1.0) / 3.0))
    act_term = 15.0 * max(0.0, min(1.0, actionable_frac))
    vol_term = min(15.0, 5.0 * float(np.log1p(max(0, complaints))))
    rate_term = min(15.0, max(0.0, float(rate_pct))) if pd.notna(rate_pct) else 0.0
    trend_term = min(10.0, max(0.0, float(trend_pp))) if pd.notna(trend_pp) else 0.0
    store_term = min(10.0, 2.0 * max(0, affected_stores))
    em_term = 10.0 if emerging_alerts > 0 else 0.0
    ev_term = min(10.0, 2.5 * max(0, evidence_count))
    return round(sev_base + sev_mix + act_term + vol_term + rate_term + trend_term + store_term + em_term + ev_term, 2)


def summary(
    master: pd.DataFrame,
    week: Any,
    group: str = 'issue_type_id',
    flags: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Summarise operational issues for a week with exposure-normalised rates, trends and management priority."""
    week_ts = pd.Timestamp(week).normalize()
    ws = _norm_week(master['week_start'])
    cur = master[ws.eq(week_ts)]
    op = cur[cur['is_operational'].astype(bool)]
    if op.empty:
        return pd.DataFrame()

    comp = rate_comparison(master, week_ts, [group])
    comp_map = comp.set_index(group, drop=False).to_dict('index')

    flags_week = pd.DataFrame()
    if flags is not None and not flags.empty:
        fw = flags.copy()
        if 'as_of_week_start' in fw.columns:
            w_str = week_ts.strftime('%Y-%m-%d')
            fw = fw[pd.to_datetime(fw['as_of_week_start'], errors='coerce').dt.strftime('%Y-%m-%d').eq(w_str)]
        if not fw.empty and 'store_id' in fw.columns:
            scoped_stores = set(cur['store_id_resolved'].dropna().astype(str).str.upper())
            if scoped_stores:
                fw = fw[fw['store_id'].astype(str).str.upper().isin(scoped_stores)]
        flags_week = fw

    rows: list[dict[str, Any]] = []
    for key, g in op.groupby(group, dropna=False):
        g_sorted = sort_evidence_deterministic(g, SEVERITY)
        stats_row = comp_map.get(key, {})
        rate = float(stats_row.get('complaint_rate_pct', len(g) / len(cur) * 100.0 if len(cur) else np.nan))
        prev_rate = stats_row.get('prev_rate_pct', np.nan)
        trend = stats_row.get('trend_pp', np.nan)
        exposure = int(stats_row.get('exposure_feedback', len(cur)))

        sev_ranks = g_sorted['severity'].map(SEVERITY)
        sev = max(g_sorted['severity'], key=SEVERITY.get)
        n_stores = int(g_sorted['store_id_resolved'].dropna().nunique())
        ev_count = int(g_sorted['evidence_ok'].astype(bool).sum()) if 'evidence_ok' in g_sorted else int(len(g_sorted))

        if flags_week.empty:
            em_count = 0
        elif group == 'issue_type_id':
            em_count = int(flags_week['issue_type_id'].eq(key).sum())
        elif group == 'store_id_resolved':
            em_count = int(flags_week['store_id'].astype(str).str.upper().eq(str(key).upper()).sum())
        else:
            em_count = int(flags_week['issue_type_id'].isin(g_sorted['issue_type_id'].unique()).sum())

        prio = compute_priority(
            max_severity=sev,
            mean_severity_rank=float(sev_ranks.mean()),
            actionable_frac=float(g_sorted['actionable'].mean()),
            complaints=int(len(g_sorted)),
            rate_pct=rate,
            trend_pp=trend,
            affected_stores=n_stores,
            emerging_alerts=em_count,
            evidence_count=ev_count,
        )

        # Deterministic affected store list ordered by complaint count desc, store_name asc.
        store_sub = g_sorted[g_sorted['store_id_resolved'].notna()]
        if not store_sub.empty:
            st_df = (
                store_sub.assign(
                    sid=store_sub['store_id_resolved'].astype(str),
                    sname=store_sub['store_name'].fillna(store_sub['store_id_resolved']).astype(str),
                )
                .groupby(['sid', 'sname'], as_index=False)
                .size()
                .sort_values(['size', 'sname', 'sid'], ascending=[False, True, True], kind='mergesort')
            )
            store_ids_str = ';'.join(st_df['sid'].tolist())
            store_names_str = ', '.join(f"{r.sname} ({r.sid})" for r in st_df.itertuples(index=False))
        else:
            store_ids_str = ''
            store_names_str = ''

        first_row = g_sorted.iloc[0]
        rows.append({
            group: key,
            'issue_type': first_row['issue_type'],
            'owner_function': first_row['owner_function'],
            'complaints': int(len(g_sorted)),
            'exposure': exposure,
            'rate_pct': rate,
            'prev_rate_pct': prev_rate,
            'affected_stores': n_stores,
            'affected_store_ids': store_ids_str,
            'affected_store_names': store_names_str,
            'severity': sev,
            'critical_count': int(g_sorted['severity'].eq('critical').sum()),
            'high_or_critical_count': int(g_sorted['severity'].isin(['high', 'critical']).sum()),
            'actionable_count': int(g_sorted['actionable'].sum()),
            'actionable_pct': round(100.0 * float(g_sorted['actionable'].mean()), 1),
            'evidence_count': ev_count,
            'emerging_alerts': em_count,
            'trend_pp': trend,
            'priority': prio,
            'evidence_ids': ';'.join(g_sorted['feedback_id'].astype(str).head(5)),
            'quotes': ' | '.join(g_sorted['text'].astype(str).head(2)),
            'recommended_action': action(first_row),
        })

    return pd.DataFrame(rows).sort_values(
        ['priority', 'complaints', 'affected_stores', group],
        ascending=[False, False, False, True],
        kind='mergesort',
    ).reset_index(drop=True)


def reports(
    master: pd.DataFrame,
    flags: pd.DataFrame | None,
    out: str | Path,
    *,
    write_html: bool = True,
    write_pdf: bool = True,
    progress_cb: Callable[[int, int], Any] | None = None,
) -> dict[str, int]:
    """Generate the weekly one-page briefs (HTML and PDF) and their appendices."""
    return generate_reports(
        master,
        flags,
        out,
        summary_fn=summary,
        severity_rank=SEVERITY,
        write_html=write_html,
        write_pdf=write_pdf,
        progress_cb=progress_cb,
    )


def build(
    data: str | Path,
    out: str | Path,
    *,
    write_submission: bool = True,
    submission_dir: str | Path | None = None,
    write_html: bool = True,
    write_pdf: bool = True,
    progress_cb: Callable[[float, str], Any] | None = None,
) -> dict[str, Any]:
    """Run full analytical CLI pipeline independently of Streamlit without modifying frozen H_final."""
    t0 = time.perf_counter()
    notify = progress_cb or (lambda fraction, message: None)
    data_dir = Path(data)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    refs = load_refs(data_dir)
    fb = pd.read_csv(data_dir / 'feedback.csv', dtype={'store_id': str})
    audit = validate(fb, refs)
    audit["public_pack"] = is_public_pack(data_dir)

    labels_path = data_dir / 'feedback_labels_train.csv'
    if labels_path.exists():
        audit['labels_audit'] = validate_labels(pd.read_csv(labels_path), fb, refs)

    notify(0.05, f'Classifying {len(fb):,} feedback records with the saved model...')
    pipe, how = load_classifier(data_dir)
    pred = pipe.classify(fb, data_dir)
    if len(pred) != len(fb) or pred['feedback_id'].duplicated().any():
        raise ValueError('Classifier output must preserve 1:1 unique feedback_id rows')

    master = enrich(fb, pred, refs)
    master['incident_id'] = assign_incidents(master)
    enriched_audit = validate_enriched(fb, pred, master, refs)
    audit['enriched_audit'] = enriched_audit
    if not enriched_audit['ok']:
        raise ValueError(f"Enriched dataset validation failed: {enriched_audit['errors']}")

    notify(0.30, 'Looking for emerging issues in every week...')
    cube = build_cube(master, refs, int(master['week_index'].max()))
    selected, _ = run_config(cube, FINAL_CONFIG)
    flags = cite_evidence(cube, selected)
    check = EvidenceChecker(fb, refs, dict(zip(pred['feedback_id'], pred['issue_type_id']))).check(flags)
    if not check.empty and not check['flag_valid'].all():
        raise AssertionError('Selected flags failed official evidence validation')

    details = []
    cache = LamCache(cube)
    lam, _ = cache.get(norm='expected', window=12, prior_m=100, chain='both')
    parts = [score_config(cube, p, cache)[0] / p[THRESH_KEY[p['det']]] for p in FINAL_CONFIG['parts']]
    for r in selected.itertuples():
        details.append({
            'expected': lam[r.s, r.i, r.w],
            'observed': r.count,
            'ranking_score': r.score,
            'signals': ', '.join(p['det'] for p, s in zip(FINAL_CONFIG['parts'], parts) if s[r.s, r.i, r.w] >= 1),
            'store_name': cube.store_names[r.s],
        })
    detail_cols = ['expected', 'observed', 'ranking_score', 'signals', 'store_name']
    detailed = pd.concat([flags, pd.DataFrame(details, columns=detail_cols)], axis=1)

    pred.to_csv(out_dir / 'predictions_detailed.csv', index=False)
    master.to_csv(out_dir / 'feedback_enriched.csv', index=False)
    detailed.to_csv(out_dir / 'alerts_detailed.csv', index=False)
    incident_table(master).to_csv(out_dir / 'incidents.csv', index=False)
    detector_trace(cube, FINAL_CONFIG, selected).to_csv(out_dir / 'detector_trace.csv', index=False)
    check.to_csv(out_dir / 'evidence_validation.csv', index=False)
    refs['taxonomy'].to_csv(out_dir / 'taxonomy.csv', index=False)

    if write_submission:
        sub = Path(submission_dir) if submission_dir is not None else out_dir.parent.parent / 'submission'
        sub.mkdir(parents=True, exist_ok=True)
        pred[['feedback_id', 'issue_type_id', 'severity', 'actionable']].to_csv(sub / 'R5_predictions.csv', index=False)
        flags.to_csv(sub / 'R5_emerging_flags.csv', index=False)
        (sub / 'detector_cmd.txt').write_text('python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}\n')

    report_info = reports(
        master, detailed, out_dir / 'reports', write_html=write_html, write_pdf=write_pdf,
        progress_cb=lambda done, total: notify(0.35 + 0.65 * done / total, f'Writing regional reports (week {done} of {total})...'),
    )
    audit.update(
        classifier=how,
        incidents=incident_counts(master),
        flags=int(len(flags)),
        valid_flags=int(check['flag_valid'].sum()) if len(check) else 0,
        reports=report_info,
        build_seconds=round(time.perf_counter() - t0, 3),
    )
    (out_dir / 'build_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit


def problem_groups(cur: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Incident cards for a selection: one row per incident (see incidents.py), so one problem reported through several
    channels appears once. Serious records without a store stay separate, because nothing shows they belong together."""
    d = cur[cur['is_operational'].astype(bool) & (cur['actionable'].eq(1) | is_serious(cur))]
    if d.empty:
        return pd.DataFrame()
    if 'incident_id' not in d:
        d = d.assign(incident_id=assign_incidents(d))
    flagged = set() if flags is None or flags.empty else set(zip(flags['store_id'].astype(str), flags['issue_type_id'].astype(str)))
    out = incident_table(d)
    review = d.groupby('incident_id')['needs_review'].max()
    critical = d['severity'].eq('critical').groupby(d['incident_id']).sum()
    escalated = is_escalated(d).groupby(d['incident_id']).any()
    out['emerging'] = [(str(s), str(i)) in flagged for s, i in zip(out['store_id'], out['issue_type_id'])]
    out['review_required'] = out['incident_id'].map(review).eq(1)
    out['critical_reports'] = out['incident_id'].map(critical).astype(int)
    out['escalated'] = out['incident_id'].map(escalated).astype(bool)
    out['recommended_action'] = [action(r) for r in out[['issue_type_id', 'owner_function', 'severity']].to_dict('records')]
    out['region'] = out['region'].where(out['store_id'].notna(), CHAIN_WIDE)
    out['store_name'] = out['store_name'].where(out['store_id'].notna(), 'Store not identified')
    out['store_id'] = out['store_id'].fillna('')
    out['_rank'] = out['severity'].map(SEVERITY)
    return (out.sort_values(['_rank', 'escalated', 'emerging', 'critical_reports', 'reports', 'store_name', 'issue_type_id', 'incident_id'],
                            ascending=[False, False, False, False, False, True, True, True], kind='mergesort')
            .drop(columns='_rank').reset_index(drop=True))
