"""Comprehensive tests for validation, exposure-normalised aggregation, priority, actions, and HTML/PDF reports."""
from __future__ import annotations

import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
FULL_CODE = HERE.parent
ROOT = FULL_CODE.parent
sys.path.insert(0, str(FULL_CODE))

from emerging.config import FINAL_CONFIG
from emerging.data import load_refs
from voice.actions import ACTION_PLAYBOOK, STEPS, get_action_details, recommend_action
from voice.backend import (
    SEVERITY,
    action,
    aggregate,
    build,
    compute_priority,
    rate_comparison,
    reports,
    summary,
    validate,
    validate_enriched,
    validate_labels,
    validate_refs,
)
from voice.reports import (
    MAX_PAGE1_ESCALATIONS,
    prepare_region_brief,
    render_appendix_html,
    render_appendix_pdf,
    render_brief_html,
    render_brief_pdf,
)


def _extract_pdf_streams(pdf_bytes: bytes) -> list[str]:
    assert pdf_bytes.startswith(b'%PDF-1.4')
    assert b'%%EOF' in pdf_bytes[-32:]
    streams = re.findall(rb'stream\n(.*?)\nendstream', pdf_bytes, re.DOTALL)
    return [zlib.decompress(s).decode('latin-1') for s in streams]


def _pdf_page_count(pdf_bytes: bytes) -> int:
    m = re.search(rb'/Type /Pages /Kids \[[^\]]*\] /Count (\d+)', pdf_bytes)
    assert m is not None
    return int(m.group(1))


def _load_sample_artifacts():
    m = pd.read_csv(FULL_CODE / 'artifacts' / 'feedback_enriched.csv', parse_dates=['created_at', 'week_start', 'week_end'])
    f = pd.read_csv(FULL_CODE / 'artifacts' / 'alerts_detailed.csv')
    return m, f


# --------------------------------------------------------------------------- 1. Validation & audit errors
def test_validation_all_csv_schemas_and_joins_preserve_original():
    refs = load_refs(ROOT / 'data')
    fb = pd.read_csv(ROOT / 'data' / 'feedback.csv', dtype={'store_id': str})
    fb_before = fb.copy(deep=True)

    audit = validate(fb, refs)
    assert audit['rows'] == 39769
    assert audit['invalid_store'] == 0
    assert audit['out_of_calendar'] == 0
    assert audit['invalid_channel'] == 0
    assert audit['invalid_rating'] == 0
    assert audit['original_data_preserved'] is True
    assert all(audit['schema_checks'].values())
    assert audit['join_checks']['store_id_join_ok'] is True
    assert audit['join_checks']['calendar_join_ok'] is True
    assert audit['errors'] == []
    pd.testing.assert_frame_equal(fb, fb_before)

    # Fatal schema checks on store_master, taxonomy, and calendar.
    bad_sm = {**refs, 'store_master': refs['store_master'].drop(columns=['region'])}
    with pytest.raises(ValueError):
        validate_refs(bad_sm)

    bad_tax = refs['taxonomy'].copy()
    bad_tax.loc[0, 'policy_severity_floor'] = 'extreme'
    with pytest.raises(ValueError):
        validate_refs({**refs, 'taxonomy': bad_tax})

    bad_cal = refs['calendar'].copy()
    bad_cal.loc[1, 'week_index'] = bad_cal.loc[0, 'week_index']
    with pytest.raises(ValueError):
        validate_refs({**refs, 'calendar': bad_cal})

    # Non-strict audit captures join/data anomalies without mutating original fb.
    fb_dirty = fb.head(10).copy()
    fb_dirty.loc[0, 'store_id'] = 'ST-UNKNOWN'
    fb_dirty.loc[1, 'created_at'] = '2099-01-01T10:00:00'
    fb_dirty.loc[2, 'channel'] = 'carrier_pigeon'
    fb_dirty.loc[3, 'rating'] = 99
    fb_dirty.loc[4, 'text'] = '   '
    fb_dirty_snap = fb_dirty.copy(deep=True)

    dirty_audit = validate(fb_dirty, refs, strict=False)
    assert dirty_audit['invalid_store'] == 1
    assert dirty_audit['out_of_calendar'] == 1
    assert dirty_audit['invalid_channel'] == 1
    assert dirty_audit['invalid_rating'] == 1
    assert dirty_audit['empty_text'] == 1
    codes = {e['code'] for e in dirty_audit['errors']}
    assert {'invalid_store_id', 'created_at_outside_calendar', 'invalid_channel', 'invalid_rating', 'empty_text'} <= codes
    pd.testing.assert_frame_equal(fb_dirty, fb_dirty_snap)

    # Labels and enriched join audits.
    labels = pd.read_csv(ROOT / 'data' / 'feedback_labels_train.csv')
    lbl_audit = validate_labels(labels, fb, refs)
    assert lbl_audit['ok'] is True and lbl_audit['rows'] == len(labels)

    bad_lbl = labels.head(3).copy()
    bad_lbl.loc[0, 'issue_type_id'] = 'IT99'
    bad_lbl_audit = validate_labels(bad_lbl, fb, refs)
    assert bad_lbl_audit['ok'] is False
    assert any(e['code'] == 'unknown_issue_type' for e in bad_lbl_audit['errors'])

    m, _ = _load_sample_artifacts()
    pred = pd.read_csv(FULL_CODE / 'artifacts' / 'predictions_detailed.csv')
    enr_audit = validate_enriched(fb, pred, m, refs)
    assert enr_audit['ok'] is True
    assert enr_audit['unmatched_taxonomy'] == 0
    assert enr_audit['unmatched_calendar'] == 0
    assert enr_audit['unmatched_store'] == 0

    tampered = m.copy()
    tampered.loc[0, 'text'] = 'tampered text'
    assert validate_enriched(fb, pred, tampered, refs)['ok'] is False


# --------------------------------------------------------------------------- 2. Exposure-normalised aggregation
def test_exposure_normalised_aggregation_and_rate_comparison():
    m, _ = _load_sample_artifacts()
    week = pd.Timestamp('2026-05-18')
    wk_m = m[m['week_start'].eq(week)]

    # By region + issue_type_id: denominator MUST be regional feedback exposure, NOT issue count.
    by_reg_issue = aggregate(wk_m, ['region', 'issue_type_id'])
    by_reg = aggregate(wk_m, ['region']).set_index('region')

    for reg in ['North', 'East', 'South', 'West', 'Central']:
        sub = by_reg_issue[by_reg_issue['region'].eq(reg)]
        assert (sub['exposure_feedback'] == by_reg.loc[reg, 'exposure_feedback']).all()
        op_sub = sub[sub['issue_type_id'].str.startswith('IT')]
        assert op_sub['complaint_rate_pct'].max() < 100.0
        assert pytest.approx(op_sub['complaint_rate_pct'].sum(), abs=1e-6) == by_reg.loc[reg, 'complaint_rate_pct']

    # Footfall exposure: only observed store-weeks, never zero-fabricated; unresolved yields NaN footfall rate.
    nan_reg = by_reg[by_reg.index.isna()].iloc[0]
    assert np.isnan(nan_reg['complaints_per_10k_footfall'])
    assert by_reg.loc['East', 'footfall_exposure'] > 0
    assert by_reg.loc['East', 'complaints_per_10k_footfall'] > 0

    # Global issue/department rollup uses total exposure, not group count.
    by_dept = aggregate(wk_m, ['owner_function'])
    assert (by_dept['exposure_feedback'] == len(wk_m)).all()

    # Rate comparison: week 1 has no prior exposure -> trend_pp is NaN; week 2 has prior exposure -> valid trend_pp.
    first_week = m['week_start'].min()
    rc1 = rate_comparison(m, first_week, ['region', 'issue_type_id'])
    assert rc1['prev_rate_pct'].isna().all()
    assert rc1['trend_pp'].isna().all()

    rc2 = rate_comparison(m, first_week + pd.Timedelta(weeks=1), ['region'])
    assert rc2['prev_rate_pct'].notna().all()
    assert np.allclose(rc2['trend_pp'], rc2['complaint_rate_pct'] - rc2['prev_rate_pct'])

    # Missing previous exposure for a store in week w-1 yields NaN trend, not 0.
    synthetic = wk_m[wk_m['store_id_resolved'].notna()].head(5).copy()
    rc_synth = rate_comparison(synthetic, week, ['store_id_resolved'])
    assert rc_synth['trend_pp'].isna().all()

    # Observed previous exposure with 0 complaints for an issue yields prev_rate_pct == 0.0 and valid trend_pp.
    prev_wk = week - pd.Timedelta(weeks=1)
    prev_only_ni = m[m['week_start'].eq(prev_wk) & ~m['is_operational']].head(4).copy()
    cur_with_it = m[m['week_start'].eq(week) & m['issue_type_id'].eq('IT06') & m['region'].eq('East')].head(2).copy()
    prev_only_ni['region'] = 'East'
    two_wk_synth = pd.concat([prev_only_ni, cur_with_it], ignore_index=True)
    rc_zero_prior = rate_comparison(two_wk_synth, week, ['region', 'issue_type_id'])
    assert rc_zero_prior.loc[0, 'prev_rate_pct'] == 0.0
    assert pytest.approx(rc_zero_prior.loc[0, 'trend_pp']) == rc_zero_prior.loc[0, 'complaint_rate_pct']


# --------------------------------------------------------------------------- 3. Management priority & frozen H_final
def test_management_priority_factors_and_frozen_h_final():
    base = dict(
        max_severity='high',
        mean_severity_rank=3.0,
        actionable_frac=0.5,
        complaints=4,
        rate_pct=4.0,
        trend_pp=1.0,
        affected_stores=2,
        emerging_alerts=0,
        evidence_count=2,
    )
    p_base = compute_priority(**base)

    # Severity band strictly dominates: 1 critical with zero extras outranks max possible high.
    p_crit_min = compute_priority(
        max_severity='critical', mean_severity_rank=4.0, actionable_frac=0.0,
        complaints=1, rate_pct=0.0, trend_pp=0.0, affected_stores=0, emerging_alerts=0, evidence_count=0,
    )
    p_high_max = compute_priority(
        max_severity='high', mean_severity_rank=3.9, actionable_frac=1.0,
        complaints=500, rate_pct=80.0, trend_pp=50.0, affected_stores=30, emerging_alerts=3, evidence_count=20,
    )
    assert p_crit_min > p_high_max

    # Every management factor strictly increases priority when elevated independently.
    assert compute_priority(**{**base, 'mean_severity_rank': 3.5}) > p_base
    assert compute_priority(**{**base, 'actionable_frac': 0.9}) > p_base
    assert compute_priority(**{**base, 'complaints': 12}) > p_base
    assert compute_priority(**{**base, 'rate_pct': 10.0}) > p_base
    assert compute_priority(**{**base, 'trend_pp': 5.0}) > p_base
    assert compute_priority(**{**base, 'affected_stores': 5}) > p_base
    assert compute_priority(**{**base, 'emerging_alerts': 1}) > p_base
    assert compute_priority(**{**base, 'evidence_count': 4}) > p_base

    # Frozen H_final config remains untouched.
    assert FINAL_CONFIG['name'] == 'H_final_ewma+cusum+week'
    assert FINAL_CONFIG['select'] == {'k': 3, 'min_evidence': 2, 'suppress_weeks': 4, 'worsen': 2.0}

    # summary() reflects emerging boost when flags passed without modifying H_final.
    m, f = _load_sample_artifacts()
    east = m[m['region'].eq('East')]
    s_no_flags = summary(east, '2026-05-18').set_index('issue_type_id')
    s_with_flags = summary(east, '2026-05-18', flags=f).set_index('issue_type_id')
    assert s_with_flags.loc['IT17', 'emerging_alerts'] == 1
    assert s_with_flags.loc['IT17', 'priority'] > s_no_flags.loc['IT17', 'priority']
    assert 'Saffron Market Kankarbagh (ST-D69EG)' in s_with_flags.loc['IT17', 'affected_store_names']


# --------------------------------------------------------------------------- 4. Actions playbook
def test_actions_playbook_and_recommendation():
    assert len(STEPS) == 30
    for idx in range(1, 31):
        code = f'IT{idx:02d}'
        assert code in ACTION_PLAYBOOK
        d = get_action_details(code, severity='critical')
        assert 'Immediate same-day escalation' in d['text']
        assert 'proposed, not executed' in d['text']
    ni = recommend_action({'issue_type_id': 'NI01', 'owner_function': 'None (not actionable)', 'severity': 'low'})
    assert 'proposed, not executed' in ni
    act_str = action({'issue_type_id': 'IT10', 'owner_function': 'Store Ops', 'severity': 'critical'}).lower()
    assert 'proposed, not executed' in act_str
    assert 'temperature logs' in act_str


# --------------------------------------------------------------------------- 5. Complete deterministic HTML + PDF briefs & appendix
def test_regional_brief_completeness_determinism_and_native_pdf(tmp_path):
    m, f = _load_sample_artifacts()
    east_week = '2026-05-18'

    brief1 = prepare_region_brief(m, f, east_week, 'East', summary_fn=summary, severity_rank=SEVERITY)
    m_shuffled = m.sample(frac=1.0, random_state=123).reset_index(drop=True)
    f_shuffled = f.sample(frac=1.0, random_state=123).reset_index(drop=True)
    brief2 = prepare_region_brief(m_shuffled, f_shuffled, east_week, 'East', summary_fn=summary, severity_rank=SEVERITY)

    html1 = render_brief_html(brief1)
    html2 = render_brief_html(brief2)
    pdf1 = render_brief_pdf(brief1)
    pdf2 = render_brief_pdf(brief2)

    # Strict determinism under row shuffling.
    assert html1 == html2
    assert pdf1 == pdf2

    # Required content in brief & HTML.
    assert len(brief1['top_concerns']) == 5
    assert brief1['kpis']['unresolved_week_total'] > 0
    assert brief1['kpis']['needs_review_region'] >= 0
    assert 'Saffron Market Kankarbagh (ST-D69EG' in html1
    assert '25 observed vs' in html1
    assert 'ewma, cusum, count' in html1
    assert 'name no store and are in the chain-wide brief' in html1
    assert 'appendix/2026-05-18_East_appendix.html' in html1

    # The brief is always exactly one page; every critical & high ID is preserved in the appendix.
    assert _pdf_page_count(pdf1) == 1
    esc_pdf, esc_html = render_appendix_pdf(brief1), render_appendix_html(brief1)
    assert esc_pdf == render_appendix_pdf(brief2) and esc_html == render_appendix_html(brief2)
    streams = _extract_pdf_streams(pdf1)
    assert len(streams) == _pdf_page_count(pdf1)
    page1_text = streams[0]
    all_pdf_text = '\n'.join(_extract_pdf_streams(esc_pdf))
    assert 'ONE-PAGE BRIEF' in page1_text
    assert '#1 ' in page1_text and '#5 ' in page1_text
    assert 'Obs 25 vs Exp' in page1_text
    assert 'ewma, cusum, count' in page1_text
    assert brief1['watch_list']
    for esc in brief1['all_escalations'] + brief1['watch_list']:
        assert esc['feedback_id'] in all_pdf_text and esc['feedback_id'] in esc_html

    # When every escalation fits on the brief, it says so.
    small = m[(m['region'].eq('East')) & (m['week_start'].eq(pd.Timestamp(east_week)))].copy()
    keep_non_hc = small[~small['severity'].isin(['high', 'critical'])].head(10)
    keep_crit = small[small['severity'].eq('critical')].head(2)
    small_sub = pd.concat([keep_non_hc, keep_crit], ignore_index=True)
    assert len(keep_crit) <= MAX_PAGE1_ESCALATIONS
    small_brief = prepare_region_brief(small_sub, f.iloc[0:0], east_week, 'East', summary_fn=summary, severity_rank=SEVERITY)
    small_pdf = render_brief_pdf(small_brief)
    assert _pdf_page_count(small_pdf) == 1
    assert 'All escalations are shown.' in render_brief_html(small_brief)

    # reports() emits paired HTML and PDF files without touching shared artifacts.
    out_rep = tmp_path / 'reports'
    rep_info = reports(small_sub, f.iloc[0:0], out_rep)
    assert rep_info == {'html_count': 2, 'pdf_count': 2, 'appendix_count': 2}      # East and the (empty) chain-wide scope
    assert len(list(out_rep.glob('*.html'))) == len(list(out_rep.glob('*.pdf'))) == 2
    assert len(list((out_rep / 'appendix').glob('*'))) == 4


# --------------------------------------------------------------------------- 6. Independent end-to-end build regeneration in tmp_path
def test_independent_build_regeneration_in_tmp(tmp_path):
    # Slice first 6 weeks of data so build() runs full classification + H_final + 36 HTML & 36 PDF reports in isolation.
    data_tmp = tmp_path / 'data'
    data_tmp.mkdir()
    for name in ('store_master.csv', 'issue_taxonomy.csv', 'week_calendar.csv'):
        (data_tmp / name).write_bytes((ROOT / 'data' / name).read_bytes())

    fb = pd.read_csv(ROOT / 'data' / 'feedback.csv', dtype={'store_id': str})
    cutoff = pd.Timestamp('2026-05-11')
    fb_sub = fb[pd.to_datetime(fb['created_at']) < cutoff].copy()
    fb_sub.to_csv(data_tmp / 'feedback.csv', index=False)

    lab = pd.read_csv(ROOT / 'data' / 'feedback_labels_train.csv')
    lab[lab['feedback_id'].isin(set(fb_sub['feedback_id']))].to_csv(data_tmp / 'feedback_labels_train.csv', index=False)

    out_tmp = tmp_path / 'artifacts'
    sub_tmp = tmp_path / 'submission'
    audit = build(data_tmp, out_tmp, submission_dir=sub_tmp)

    assert audit['rows'] == len(fb_sub)
    assert audit['labels_audit']['ok'] is True
    assert audit['enriched_audit']['ok'] is True
    assert audit['reports']['html_count'] == 36
    assert audit['reports']['pdf_count'] == 36
    assert (out_tmp / 'build_audit.json').exists()
    assert (out_tmp / 'feedback_enriched.csv').exists()
    assert (sub_tmp / 'R5_predictions.csv').exists()
    assert (sub_tmp / 'R5_emerging_flags.csv').exists()
    assert (sub_tmp / 'detector_cmd.txt').exists()
    parsed = json.loads((out_tmp / 'build_audit.json').read_text())
    assert parsed['reports']['pdf_count'] == 36
