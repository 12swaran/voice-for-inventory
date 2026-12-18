"""Category-specific proposed investigation steps and verification checklists.

These templates provide recommended next steps derived from the issue taxonomy;
they do not represent company policy mandates or completed/executed actions.
"""
from __future__ import annotations

from typing import Any

from settings import load_settings

# Preserved in IT01..IT30 order for backward compatibility.
STEPS = [
    'Check queue length and available checkout capacity; review peak staffing',
    'Review shift coverage and staffing gaps with the store manager',
    'Review the reported interaction and identify coaching needs',
    'Escalate the alleged misconduct for confidential HR review',
    'Review the staff welfare concern confidentially with HR',
    'Inspect the reported hygiene area and arrange appropriate cleaning review',
    'Inspect the reported area and assign housekeeping follow-up',
    'Inspect and secure the reported hazard; request safety review',
    'Inspect the leak and assess nearby electrical or slip hazards',
    'Check temperature logs and equipment; assess affected stock',
    'Inspect the equipment and log a maintenance assessment',
    'Check the packing or bag charge against displayed information',
    'Verify access, parking or opening information with the store',
    'Check shelf availability, stock records and replenishment',
    'Inspect the produce batch and review storage and replenishment',
    'Inspect the reported shelf and product expiry dates',
    'Preserve reported product details and escalate contamination investigation',
    'Verify product ingredients and labels; escalate the reported allergen risk',
    'Compare shelf labels and billed prices for the reported item',
    'Check offer eligibility and checkout configuration',
    'Review the reported private-label batch and product quality',
    'Review the requested assortment against local demand',
    'Check the delivery timeline and contact the fulfilment owner',
    'Reconcile the order and packing record for missing or incorrect items',
    'Review packaging, handling and delivery damage evidence',
    'Reproduce the reported application issue and capture diagnostic details',
    'Reconcile the payment reference and order status',
    'Check the return or refund status with the responsible team',
    'Reconcile the loyalty transaction and applicable coupon terms',
    'Compare the receipt, quantity and weight with the reported purchase',
]

_OWNERS = [
    'Store Ops', 'HR', 'HR', 'HR', 'HR',
    'Store Ops', 'Store Ops', 'Store Ops', 'Store Ops', 'Store Ops',
    'Store Ops', 'Store Ops', 'Store Ops', 'Supply Chain', 'Supply Chain',
    'Store Ops', 'Merchandising', 'Merchandising', 'Merchandising', 'Merchandising',
    'Merchandising', 'Merchandising', 'Supply Chain', 'Supply Chain', 'Supply Chain',
    'Digital', 'Digital', 'Digital', 'Digital', 'Store Ops',
]

_VERIFICATIONS = [
    'Check POS wait-time logs and peak counter schedule',
    'Verify shift roster attendance and floor coverage records',
    'Log supervisor observation and coaching follow-up note',
    'Preserve CCTV/shift records and record HR case reference',
    'Record confidential HR intake note and shift follow-up',
    'Document sanitation inspection and pest-control log check',
    'Log housekeeping checklist completion and area sign-off',
    'Verify hazard cordon/mitigation and safety sign-off',
    'Log roof/seepage maintenance ticket and floor-safety check',
    'Verify cold-chain temp logs and quarantine any compromised stock',
    'Log asset ticket ID and technician ETA',
    'Check billing counter bag-fee signage and receipt sample',
    'Confirm store signage, parking access and published hours',
    'Check ERP/GRN stock-on-hand and pending indent',
    'Audit FEFO/crate freshness and supplier batch quality log',
    'Audit shelf FEFO compliance and pull near-expiry/expired units',
    'Quarantine affected batch/SKU and log vendor QA escalation',
    'Audit shelf label vs ingredient spec; quarantine mislabelled batch',
    'Verify POS price file sync against shelf tag',
    'Verify promo rules in POS/app and affected transaction sample',
    'Log private-label batch code and QA sample check',
    'Log SKU demand request for regional merchandising review',
    'Check dispatch slot log and last-mile carrier SLA',
    'Audit pick-pack scan log against customer order manifest',
    'Check transit packing standard and issue replacement/credit review',
    'Capture app version, OS/device context and error logs',
    'Verify payment gateway settlement and auto-reversal status',
    'Check refund/return ticket age and payout reference',
    'Verify coupon/loyalty rule eligibility and points ledger',
    'Audit POS scan log/weighing scale calibration and receipt',
]

# Suggested product cadence per severity (configs/product.json), not company policy.
SEVERITY_SLA = load_settings('product')['escalation']['suggested_cadence']

ACTION_PLAYBOOK: dict[str, dict[str, str]] = {
    f'IT{idx:02d}': {
        'step': STEPS[idx - 1],
        'verification': _VERIFICATIONS[idx - 1],
        'default_owner': _OWNERS[idx - 1],
    }
    for idx in range(1, 31)
}
ACTION_PLAYBOOK.update({
    'NI01': {
        'step': 'Log customer compliment for store recognition',
        'verification': 'No corrective action required',
        'default_owner': 'None (not actionable)',
    },
    'NI02': {
        'step': 'Review general comment or suggestion during weekly review',
        'verification': 'Confirm whether follow-up clarification is needed',
        'default_owner': 'None (not actionable)',
    },
    'NI03': {
        'step': 'Exclude spam/irrelevant entry from operational queues',
        'verification': 'No operational action required',
        'default_owner': 'None (not actionable)',
    },
})


def _field(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    if hasattr(row, 'get'):
        val = row.get(key, default)
        return default if val is None else val
    return getattr(row, key, default)


def get_action_details(
    issue_type_id: Any,
    owner_function: Any = None,
    severity: Any = None,
) -> dict[str, str]:
    """Return structured proposed action details for an issue category and severity."""
    code = str(issue_type_id or '').strip().upper()
    entry = ACTION_PLAYBOOK.get(code)
    if entry is None and code.startswith('IT') and code[2:].isdigit():
        idx = int(code[2:])
        if 1 <= idx <= len(STEPS):
            entry = {
                'step': STEPS[idx - 1],
                'verification': _VERIFICATIONS[idx - 1],
                'default_owner': _OWNERS[idx - 1],
            }
    if entry is None:
        entry = {
            'step': 'Review the feedback and assign an appropriate operational owner',
            'verification': 'Record review outcome',
            'default_owner': 'Store Ops',
        }
    owner_str = str(owner_function or '').strip()
    if not owner_str or owner_str.lower() == 'nan':
        owner_str = entry['default_owner']
    sev_str = str(severity or '').strip().lower()
    sla = SEVERITY_SLA.get(sev_str, 'Assign an owner and record the outcome')
    text = f"{owner_str}: {entry['step']}. {entry['verification']} ({sla}; proposed, not executed)."
    return {
        'issue_type_id': code or 'UNKNOWN',
        'owner_function': owner_str,
        'step': entry['step'],
        'verification': entry['verification'],
        'sla': sla,
        'text': text,
    }


def recommend_action(row: Any) -> str:
    """Format a proposed investigation action from a row/Series/dict."""
    details = get_action_details(
        _field(row, 'issue_type_id'),
        owner_function=_field(row, 'owner_function'),
        severity=_field(row, 'severity'),
    )
    return details['text']
