"""FROZEN finalists (one tuned representative per method family) for the held-out and end-to-end evaluations.
Settings were chosen on development worlds only (tuning_2a/2b/2c). Do not edit after held-out results exist."""
from __future__ import annotations

from emerging.config import FALLBACK_CONFIG, FINAL_CONFIG

L12 = {"norm": "expected", "window": 12, "guard": 0, "prior_m": 100.0}
SEL = {"k": 3, "min_evidence": 2}
SUP = {"k": 3, "min_evidence": 2, "suppress_weeks": 4, "worsen": 2.0}


def c(name, **kw):
    return {"min_week": 4, "min_count": 2, "select": SUP, **kw, "name": name}


FINALISTS = [
    c("A2_baseline_rule_store_id_rows", det="baseline", window=8, zthr=3.0, min_count=3, count_mode="store_id_only", select=SEL),
    c("A3_baseline_rule_all_citable_rows", det="baseline", window=8, zthr=3.0, min_count=3, select=SEL),
    c("B_growth_x4_chain", det="growth", **L12, chain="both", ratio=4.0),
    c("C_zscore_footfall_z3", det="zscore", norm="footfall", window=12, zthr=3.0, floor="poisson"),
    c("D_ewma_L5.5 (fallback)", **{k: v for k, v in FALLBACK_CONFIG.items() if k != "name"}),
    c("E_cusum_rho4_h7_chain", det="cusum", **L12, chain="both", rho=4.0, h=7.0),
    c("F_poisson_thr4", det="count", dist="poisson", **L12, thr=4.0),
    c("G_poisson_thr4_chain", det="count", dist="poisson", **L12, chain="both", thr=4.0),
    {**FINAL_CONFIG, "name": "H_final_hybrid (SELECTED)"},
    {**FINAL_CONFIG, "name": "H_max_sensitivity_t1.6_rolling",
     "parts": [{**p, **({"L": 4.8} if p["det"] == "ewma" else {"h": 5.6} if p["det"] == "cusum" else {"thr": 4.8})} for p in FINAL_CONFIG["parts"]],
     "select": {"k": 3, "min_evidence": 2, "budget": "rolling", "kmax": 5, "extra_thr": 1.6, "suppress_weeks": 4, "worsen": 2.0}},
]
