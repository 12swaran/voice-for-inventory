"""Compile the hand-written independent reference labels into independent_test_labels.csv and validate them.

The labels are AI-generated (by the assistant) from the README guideline + taxonomy, written BEFORE any model was trained
or run on these rows. They are NOT official ground truth and are never read by any training / tuning script.

Run: python FULL_CODE/experiments/10_compile_independent_labels.py --dir independent_eval --data data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

VALID_IT = {f"IT{i:02d}" for i in range(1, 31)} | {"NI01", "NI02", "NI03"}
SEV = ["low", "medium", "high", "critical"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="independent_eval")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    D = Path(a.dir)
    rows = []
    for f in sorted(D.glob("labels_raw_part*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.startswith("r"):
                continue
            parts = line.split(";", 5)
            rows.append(dict(row=int(parts[0][1:]), ref_issue_type_id=parts[1], ref_severity=parts[2], ref_actionable=int(parts[3]),
                             ambiguous=int(parts[4]), uncertainty_note=parts[5] if len(parts) > 5 else ""))
    lab = pd.DataFrame(rows)
    assert lab.row.is_unique, lab[lab.row.duplicated()]
    inp = pd.read_csv(D / "independent_sample_inputs.csv")
    assert set(lab.row) == set(inp.row), (set(inp.row) - set(lab.row), set(lab.row) - set(inp.row))
    assert lab.ref_issue_type_id.isin(VALID_IT).all()
    assert lab.ref_severity.isin(SEV).all()
    tax = pd.read_csv(Path(a.data) / "issue_taxonomy.csv")
    floor = dict(zip(tax.issue_type_id, tax.policy_severity_floor))
    rk = {s: i for i, s in enumerate(SEV)}
    below = lab[lab.ref_severity.map(rk) < lab.ref_issue_type_id.map(floor).map(rk)]
    ni_bad = lab[lab.ref_issue_type_id.str.startswith("NI") & ((lab.ref_actionable == 1) | (lab.ref_severity != "low"))]
    if len(below) or len(ni_bad):
        print("POLICY VIOLATIONS IN REFERENCE LABELS:\n", below, ni_bad)
    out = inp.merge(lab, on="row")
    out.insert(1, "label_source", "AI-generated independent reference (NOT official ground truth; never used for training/tuning)")
    out.to_csv(D / "independent_test_labels.csv", index=False, encoding="utf-8")
    print(f"wrote {D / 'independent_test_labels.csv'}: {len(out)} rows, ambiguous={int(out.ambiguous.sum())}")
    print("issue dist:", out.ref_issue_type_id.value_counts().to_dict())
    print("severity:", out.ref_severity.value_counts().to_dict(), "actionable:", out.ref_actionable.value_counts().to_dict())
    print("by sample/lang:", out.groupby(["sample", "lang_heuristic"]).size().to_dict())
    print("policy check: below_floor", len(below), "non_issue_bad", len(ni_bad))


if __name__ == "__main__":
    main()
