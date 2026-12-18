"""Charts for the detector report (results/detector/charts/*.png). Reads only result files written by experiments 21-27."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import DATA, RESULTS, master_and_cube  # noqa: E402

from emerging.registry import LamCache  # noqa: E402

OUT = RESULTS / "charts"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, RED = "#2b6cb0", "#dd6b20", "#a0aec0", "#2f855a", "#c53030"

refs, fb, pred, m, cube = master_and_cube()
inc = pd.read_csv(DATA / "emerging_incidents_train.csv")
s = cube.stores.index(inc.store_ids[0].upper())
i = cube.issues.index(inc.issue_type_id[0])
on = (pd.Timestamp(inc.onset_week_start[0]) - cube.week_starts[0]).days // 7
nv = (pd.Timestamp(inc.naive_detect_week_start[0]) - cube.week_starts[0]).days // 7
weeks = np.arange(1, 14)

# 1. complaint trend + expected count for the public incident cell
lam, _ = LamCache(cube).get(norm="expected", window=12, prior_m=100.0, chain="both")   # = FINAL_CONFIG
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(weeks, cube.C[s, i, :13], color=BLUE, label=f"{inc.issue_type_id[0]} complaints at {inc.store_ids[0]} (citable)")
ax.plot(weeks[4:], np.nan_to_num(lam[s, i, 4:13]), color=ORANGE, marker="o", ms=3, label="expected count (store history + chain prior)")
ax.axvline(on + 1, color=GREY, ls="--")
ax.text(on + 1.1, ax.get_ylim()[1] * 0.9, "onset", color="#4a5568")
ax.axvline(nv + 1, color=RED, ls="--")
ax.text(nv + 1.45, ax.get_ylim()[1] * 0.75, "naive detector", color=RED)
ax.set_xlabel("week")
ax.set_ylabel("records")
ax.set_title("Public worked example: weekly complaints vs expected")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "01_public_incident_trend.png")

# 2. first valid detection week per method on the public incident
pub = json.loads((RESULTS / "public_incident_results.json").read_text())["rows"]
fin = RESULTS / "final_public_results.json"
if fin.exists():
    pub = pub + json.loads(fin.read_text())["rows"]
df = pd.DataFrame(pub)
df["week"] = df["public_first_valid_flag"].map(lambda x: (pd.Timestamp(x) - cube.week_starts[0]).days // 7 + 1 if isinstance(x, str) else np.nan)
df = df.drop_duplicates("method").sort_values(["week", "method"], na_position="last")
fig, ax = plt.subplots(figsize=(7, 0.22 * len(df) + 1.2))
y = np.arange(len(df))
ax.scatter(df["week"].fillna(14), y, c=[GREEN if w < nv + 1 else (ORANGE if w == nv + 1 else RED) for w in df["week"].fillna(99)], s=22)
ax.set_yticks(y, df["method"], fontsize=7)
ax.axvline(on + 1, color=GREY, ls="--")
ax.axvline(nv + 1, color=RED, ls="--")
ax.set_xlim(4.5, 14.5)
ax.set_xticks(range(5, 15), [str(x) for x in range(5, 14)] + ["never"])
ax.set_xlabel("first valid flag week (onset = 5, naive = 8)")
ax.invert_yaxis()
ax.set_title("Detection week on the public incident")
fig.tight_layout()
fig.savefig(OUT / "02_public_detection_week_by_method.png")

# 3. Pareto: lead score vs false alerts (development simulations)
frames = [pd.read_csv(RESULTS / f) for f in ("tuning_2a.csv", "tuning_2b.csv") if (RESULTS / f).exists()]
t = pd.concat(frames).drop_duplicates("config")
fam = t["config"].str.extract(r"^(ewma|cusum|poisson|growth|baseline_rule|hybrid_ewma\+cusum\+week|hybrid_ewma\+cusum|hybrid_ewma\+week|hybrid_week\+2wk\+cusum)")[0]
fig, ax = plt.subplots(figsize=(7, 4))
for f, g in t.groupby(fam):
    g = g.sort_values("null_world_false_alerts_per_week")
    ax.plot(g["null_world_false_alerts_per_week"], g["mean_lead_score"], marker="o", ms=3, lw=1, label=f)
ax.set_xlabel("false alerts per week on null synthetic worlds")
ax.set_ylabel("mean lead score (development worlds)")
ax.set_title("Early detection vs false-alert volume (threshold sweeps)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "03_pareto_lead_vs_false_alerts.png")

# 4. detection delay and incident score by scenario kind (finalists, held-out)
ho = RESULTS / "heldout_simulation_incidents.csv"
if ho.exists():
    p = pd.read_csv(ho)
    piv = p.pivot_table(index="kind", columns="config", values="incident_score", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(11, 4))
    piv.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("mean incident score (0..1)")
    ax.set_title("Held-out simulations: incident score by scenario type")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUT / "04_heldout_score_by_scenario.png")
    d = p[p["detected"]].pivot_table(index="kind", columns="config", values="delay_from_onset", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(11, 4))
    d.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("weeks from onset to first valid flag")
    ax.set_title("Held-out simulations: detection delay (detected incidents)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUT / "05_heldout_delay_by_scenario.png")

# 5. alert volume per week on the real data (final submission backtest)
fl = RESULTS.parent.parent / "submission" / "R5_emerging_flags.csv"
if fl.exists():
    f = pd.read_csv(fl)
    cnt = f.groupby("as_of_week_start").size().reindex([d.strftime("%Y-%m-%d") for d in cube.week_starts], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.bar(range(1, len(cnt) + 1), cnt.values, color=BLUE)
    ax.axhline(3, color=RED, ls="--", lw=1)
    ax.text(1, 3.1, "budget: 3 / week on average", color=RED, fontsize=8)
    ax.set_xlabel("week")
    ax.set_ylabel("flags")
    ax.set_title(f"Submitted flags per week (weeks 1-13: {cnt.values[:13].mean():.2f}/wk, 14-26: {cnt.values[13:].mean():.2f}/wk)")
    fig.tight_layout()
    fig.savefig(OUT / "06_alert_volume_per_week.png")

# 6. accuracy vs computational cost
hs = RESULTS / "heldout_simulation_results.csv"
if hs.exists():
    h = pd.read_csv(hs)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter(h["runtime_ms_per_world"], h["mean_lead_score"], color=BLUE)
    for r in h.itertuples():
        ax.annotate(r.config, (r.runtime_ms_per_world, r.mean_lead_score), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("detection compute per 26-week run (ms, excludes classification)")
    ax.set_ylabel("held-out mean lead score")
    ax.set_title("Accuracy vs computational cost")
    fig.tight_layout()
    fig.savefig(OUT / "07_accuracy_vs_cost.png")
print("charts:", sorted(p.name for p in OUT.glob("*.png")))
