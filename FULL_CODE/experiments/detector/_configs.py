"""Stage-1 detector configurations (one or a few sensible settings per method; tuning happens in stage 2).

All use: >= 2 evidence records, warm-up of 4 weeks of history (same as the organisers' baseline), top-3 per week.
"""
from __future__ import annotations

SEL = {"k": 3, "min_evidence": 2}
COMMON = {"min_week": 4, "select": SEL}
LAM = {"norm": "expected", "window": 8, "guard": 0, "prior_m": 100.0}


def c(name, **kw):
    cfg = {**COMMON, **kw}
    cfg["name"] = name
    return cfg


STAGE1 = [
    # A - organisers' rule on our classifier (store_id-only counting happens via the cube built for it)
    c("A2_baseline_rule_our_classifier", det="baseline", window=8, zthr=3.0, min_count=3, cube="store_id_only"),
    c("A3_baseline_rule_all_evidence_rows", det="baseline", window=8, zthr=3.0, min_count=3),
    # B - growth ratio
    c("B_growth_raw_x3", det="growth", **{**LAM, "norm": "raw"}, ratio=3.0, k0=1.0),
    c("B_growth_expected_x3", det="growth", **LAM, ratio=3.0, k0=1.0),
    c("B_growth_expected_x4", det="growth", **LAM, ratio=4.0, k0=1.0),
    # C - z-scores with different normalisations
    c("C_z_raw_abs", det="zscore", norm="raw", window=8, zthr=3.0, floor="abs"),
    c("C_z_frate_abs", det="zscore", norm="frate", window=8, zthr=3.0, floor="abs"),
    c("C_z_frate_poisson", det="zscore", norm="frate", window=8, zthr=3.0, floor="poisson"),
    c("C_z_footfall_poisson", det="zscore", norm="footfall", window=8, zthr=3.0, floor="poisson"),
    c("C_z_smoothed_poisson", det="zscore", norm="smoothed", window=8, zthr=3.0, floor="poisson"),
    # D - EWMA of standardised residuals
    c("D_ewma_a0.3_L3", det="ewma", **LAM, alpha=0.3, L=3.0),
    c("D_ewma_a0.5_L3", det="ewma", **LAM, alpha=0.5, L=3.0),
    # E - Poisson CUSUM
    c("E_cusum_rho2_h3", det="cusum", **LAM, rho=2.0, h=3.0),
    c("E_cusum_rho4_h3", det="cusum", **LAM, rho=4.0, h=3.0),
    # F - count tails (normalisation compared inside the Poisson family)
    c("F_poisson_raw", det="count", dist="poisson", **{**LAM, "norm": "raw"}, thr=3.0),
    c("F_poisson_frate", det="count", dist="poisson", **{**LAM, "norm": "frate"}, thr=3.0),
    c("F_poisson_footfall", det="count", dist="poisson", **{**LAM, "norm": "footfall"}, thr=3.0),
    c("F_poisson_smoothed", det="count", dist="poisson", **{**LAM, "norm": "smoothed"}, thr=3.0),
    c("F_poisson_expected", det="count", dist="poisson", **LAM, thr=3.0),
    c("F_nb_expected", det="count", dist="nb", phi=0.15, **LAM, thr=3.0),
    c("F_binom_expected", det="count", dist="binom", **LAM, thr=3.0),
    # G - local versus chain-wide
    c("G_poisson_chain", det="count", dist="poisson", **LAM, chain="chain", thr=3.0),
    c("G_poisson_region", det="count", dist="poisson", **LAM, chain="region", thr=3.0),
    c("G_poisson_both", det="count", dist="poisson", **LAM, chain="both", thr=3.0),
    # H - hybrid: single-week tail OR two-week pooled tail OR CUSUM, all with chain adjustment
    c("H_hybrid_week+2wk+cusum", det="hybrid", parts=[
        {"det": "count", "dist": "poisson", **LAM, "chain": "both", "thr": 3.0, "min_week": 4},
        {"det": "multiweek", "span": 2, **LAM, "chain": "both", "thr": 4.0, "min_week": 4},
        {"det": "cusum", **LAM, "chain": "both", "rho": 3.0, "h": 4.0, "min_week": 4}]),
    c("H_hybrid_week+2wk", det="hybrid", parts=[
        {"det": "count", "dist": "poisson", **LAM, "chain": "both", "thr": 3.0, "min_week": 4},
        {"det": "multiweek", "span": 2, **LAM, "chain": "both", "thr": 4.0, "min_week": 4}]),
]
