"""Phase 15: CPU / RAM / offline benchmark of the COMPLETE weekly detector command (model load, reading, classification,
store resolution, enrichment, aggregation, scoring, evidence, CSV writing), run as a fresh process each time.

* early / middle / late weeks on the original data, and a late week on a disguised copy (if present)
* peak RAM of the child process sampled with psutil every 50 ms
* offline: the same command run with every socket connection blocked (it must still succeed and give identical flags)
Outputs: results/detector/detector_cpu_benchmark.json
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil

from _common import DATA, RESULTS, ROOT, WORK

cmd_t = (ROOT / "submission" / "detector_cmd.txt").read_text().strip()
cal = pd.read_csv(DATA / "week_calendar.csv")


def run(feedback: Path, asof: str, out: Path, offline=False):
    cmd = cmd_t.format(feedback=str(feedback), asof=asof, out=str(out)).split()
    cmd[0] = sys.executable
    if offline:   # block all network access inside the detector process, then run the script unchanged
        script = cmd[1]
        cmd = [sys.executable, "-c",
               "import socket,sys,runpy\n"
               "def _deny(*a,**k): raise RuntimeError('network access attempted')\n"
               "socket.socket.connect=_deny; socket.create_connection=_deny; socket.getaddrinfo=_deny\n"
               f"sys.argv={[script] + cmd[2:]!r}\n"
               f"runpy.run_path({script!r}, run_name='__main__')"]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    t = time.perf_counter()
    cpu0 = psutil.cpu_times()
    p = psutil.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    peak = 0
    while p.poll() is None:
        try:   # on Windows the venv python.exe is a launcher that spawns the real interpreter: include child processes
            procs = [p] + p.children(recursive=True)
            peak = max(peak, sum(q.memory_info().rss for q in procs))
        except psutil.Error:
            pass
        time.sleep(0.05)
    out_s, err_s = p.communicate()
    wall = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(err_s[-3000:])
    import re
    m = re.search(r"peak RAM (\d+) MB", out_s)
    return {"wall_s": round(wall, 2), "peak_rss_mb_sampled": round(peak / 2**20, 1),
            "peak_ram_mb_self_reported": int(m.group(1)) if m else None, "stdout": out_s.strip()}


res = {"machine": {"cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
                   "python": platform.python_version(), "os": platform.platform()}, "runs": []}
bench = WORK / "bench"
bench.mkdir(exist_ok=True)
for label, w in (("early_week_3", 3), ("middle_week_13", 13), ("late_week_26", 26)):
    r = run(DATA / "feedback.csv", cal["week_end"][w - 1], bench / f"{label}.csv")
    res["runs"].append({"case": label, **r})
    print(label, r, flush=True)
r = run(DATA / "feedback.csv", cal["week_end"][25], bench / "late_week_26_offline.csv", offline=True)
same = pd.read_csv(bench / "late_week_26_offline.csv").equals(pd.read_csv(bench / "late_week_26.csv"))
res["runs"].append({"case": "late_week_26_sockets_blocked", **r, "identical_to_online_run": bool(same)})
print("offline", r, same, flush=True)
dis = sorted(WORK.glob("disguised_shift*/feedback.csv"))
if dis:
    dc = pd.read_csv(dis[0].parent / "week_calendar.csv")
    r = run(dis[0], dc["week_end"].iloc[-1], bench / "disguised_late.csv")
    res["runs"].append({"case": f"disguised_late_week ({dis[0].parent.name})", **r})
    print("disguised", r, flush=True)
res["limit_s"] = 600
res["max_wall_s"] = max(x["wall_s"] for x in res["runs"])
res["headroom_x"] = round(600 / res["max_wall_s"], 1)
(RESULTS / "detector_cpu_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=2))
