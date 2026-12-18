"""Offline + interface acceptance test for the handover.

    python FULL_CODE/tests/test_engine_offline.py      # prints every check
    python -m pytest FULL_CODE/tests -q                # runs the same script in its own process

Sockets are blocked only when this file runs as a script, so other tests in a pytest session keep their network stack.

Checks
1. Network is blocked inside this process: socket.connect raises; HF/transformers offline env vars are set.
2. Importing the engine and classifying pulls in NO Hugging Face / ONNX / torch module.
3. The committed model file matches its sha256 and loads without the data folder (bundled assets).
4. classify_feedback() accepts: a DataFrame with only `text`; a list of texts; full feedback.csv-style rows. It produces valid
   labels only, with one row per input in input order.
5. Rules hold on the output:
   - severity is >= the policy floor;
   - NI* rows are low and not actionable;
   - store-dependent rows with no store are not actionable.
6. Determinism: classifying the same rows twice gives identical output.
7. Disguised data: shuffled ids + dates shifted by 5 weeks + a data_dir copy gives the same labels.
8. The submission file R5_predictions.csv passes the README checklist and equals a fresh classify() of feedback.csv.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _blocked(*a, **k):
    raise OSError("network disabled by offline test")


def block_network() -> None:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    socket.socket.connect = _blocked
    socket.socket.connect_ex = _blocked
    socket.create_connection = _blocked


RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def main() -> None:
    block_network()          # before the engine is imported
    try:
        socket.create_connection(("huggingface.co", 443), timeout=2)
        check("network blocked", False)
    except OSError:
        check("network blocked", True)

    t = time.perf_counter()
    from vos_classifier import classify_feedback, load_engine
    from vos_classifier.pipeline import DEFAULT_MODEL_PATH
    from vos_classifier.policy import NO_STORE_NEEDED, NON_ISSUE, SEV_RANK

    # 3. model integrity + load with bundled assets
    sha_expected = (DEFAULT_MODEL_PATH.parent / "vos_tfidf_v1.sha256").read_text().split()[0]
    sha = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()
    check("model sha256 matches", sha == sha_expected, sha[:16])
    eng = load_engine()
    check("model loads; assets bundled", set(eng.assets) == {"store_master", "week_calendar", "taxonomy"},
          f"engine {eng.meta.get('engine_version')} trained on {eng.meta.get('n_train')} labels")
    tax = eng.assets["taxonomy"]
    floor = dict(zip(tax.issue_type_id, tax.policy_severity_floor))
    valid_it = set(tax.issue_type_id)

    # 4. input forms
    texts = ["Billing queue was 40 minutes at Kothrud, only 2 counters open",
             "mere bachche ko allergy hai, cookies mein peanut tha par label pe nahi likha",
             "atta madhe kaachecha tukda hota, majhya mulachya tondala jakham zali",
             "app la payment fail aachu aana kaasu cut aayiduchu",
             "Great service today, thank you!", "Buy cheap followers now!!! click here"]
    p_list = classify_feedback(texts)
    p_df = classify_feedback(pd.DataFrame({"text": texts}))
    check("list input -> one row per text, same order", len(p_list) == len(texts) and p_list.feedback_id.tolist() == [f"NEW-{i:06d}" for i in range(len(texts))])
    check("DataFrame(text only) == list input", p_list[["issue_type_id", "severity", "actionable"]].equals(p_df[["issue_type_id", "severity", "actionable"]]))
    single = eng.classify_text("cashier grabbed my hand and snatched the bill at counter 4", channel="call_centre_ticket")
    check("classify_text works", single["issue_type_id"] in valid_it, f"-> {single['issue_type_id']}/{single['severity']}/{single['actionable']}")
    print(p_list[["issue_type_id", "issue_type_name", "severity", "actionable", "needs_review", "lang"]].to_string())

    fb = pd.read_csv(ROOT / "data" / "feedback.csv", dtype={"store_id": str})
    t1 = time.perf_counter()
    pred = classify_feedback(fb)
    secs = time.perf_counter() - t1
    check("full feedback.csv classified", len(pred) == len(fb) and (pred.feedback_id.values == fb.feedback_id.values).all(),
          f"{len(pred)} rows in {secs:.1f}s ({len(pred) / secs:.0f} rows/s)")

    # 5. labels valid + rules
    ok_lab = pred.issue_type_id.isin(valid_it).all() and pred.severity.isin(list(SEV_RANK)).all() and pred.actionable.isin([0, 1]).all()
    check("labels valid", ok_lab)
    below = (pred.severity.map(SEV_RANK) < pred.issue_type_id.map(floor).map(SEV_RANK)).sum()
    check("no severity below policy floor", below == 0, f"{below}")
    ni = pred.issue_type_id.isin(NON_ISSUE)
    check("non-issues low + not actionable", ((pred.severity[ni] == "low") & (pred.actionable[ni] == 0)).all())
    sk = pred.store_source.isin(["store_id", "text_exact", "text_fuzzy"])
    needs = pred.issue_type_id.str.startswith("IT") & ~pred.issue_type_id.isin(NO_STORE_NEEDED)
    check("store-dependent issue without store never actionable", int((needs & ~sk & (pred.actionable == 1)).sum()) == 0)

    # 6. determinism
    again = classify_feedback(fb.sample(3000, random_state=1))
    ref = pred.set_index("feedback_id").loc[again.feedback_id, ["issue_type_id", "severity", "actionable"]].reset_index(drop=True)
    check("deterministic (re-classify 3,000 shuffled rows)", ref.equals(again[["issue_type_id", "severity", "actionable"]].reset_index(drop=True)))

    # 7. disguised copy of the data: new ids + dates shifted 5 weeks + separate data folder
    tmp = Path(tempfile.mkdtemp(prefix="vos_disguise_"))
    try:
        for f in ("store_master.csv", "issue_taxonomy.csv"):
            shutil.copy(ROOT / "data" / f, tmp / f)
        cal = pd.read_csv(ROOT / "data" / "week_calendar.csv")
        for c in ("week_start", "week_end"):
            cal[c] = (pd.to_datetime(cal[c]) + pd.Timedelta(weeks=5)).dt.strftime("%Y-%m-%d")
        cal.to_csv(tmp / "week_calendar.csv", index=False)
        d = fb.sample(5000, random_state=7).copy()
        rng = np.random.default_rng(7)
        newid = {o: "ZZ-" + "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ23456789"), 8)) for o in d.feedback_id}
        d["orig"] = d.feedback_id
        d["feedback_id"] = d.feedback_id.map(newid)
        d["created_at"] = (pd.to_datetime(d.created_at) + pd.Timedelta(weeks=5)).dt.strftime("%Y-%m-%dT%H:%M:%S")
        dp = classify_feedback(d.drop(columns="orig"), data_dir=tmp)
        base = pred.set_index("feedback_id").loc[d.orig, ["issue_type_id", "severity", "actionable"]].reset_index(drop=True)
        check("disguised ids/dates/data folder -> identical labels", base.equals(dp[["issue_type_id", "severity", "actionable"]].reset_index(drop=True)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 8. submission file
    sp = ROOT / "submission" / "R5_predictions.csv"
    if sp.exists():
        s = pd.read_csv(sp)
        fmt = (list(s.columns) == ["feedback_id", "issue_type_id", "severity", "actionable"] and len(s) == len(fb)
               and set(s.feedback_id) == set(fb.feedback_id) and not s.feedback_id.duplicated().any()
               and s.issue_type_id.isin(valid_it).all() and s.severity.isin(list(SEV_RANK)).all() and s.actionable.isin([0, 1]).all())
        check("R5_predictions.csv passes README checklist", fmt, f"{len(s)} rows")
        same = s.set_index("feedback_id").loc[pred.feedback_id, ["issue_type_id", "severity", "actionable"]].reset_index(drop=True).equals(
            pred[["issue_type_id", "severity", "actionable"]].reset_index(drop=True))
        check("R5_predictions.csv == fresh classify() of the committed model", same)
    else:
        check("R5_predictions.csv exists", False)

    # 2. no HF / ONNX / torch module was imported at any point
    heavy = sorted(m for m in sys.modules if m.split(".")[0] in {"onnxruntime", "tokenizers", "huggingface_hub", "transformers", "torch", "sentence_transformers"})
    check("no Hugging Face / ONNX / torch modules imported", not heavy, str(heavy[:5]))
    try:
        import psutil
        mi = psutil.Process().memory_info()
        print(f"peak RAM {getattr(mi, 'peak_wset', mi.rss) / 2**20:.0f} MB; total test time {time.perf_counter() - t:.1f}s")
    except ImportError:
        pass
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


def test_offline_checks_pass_in_their_own_process():
    r = subprocess.run([sys.executable, __file__], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "[FAIL]" not in r.stdout and "[PASS] network blocked" in r.stdout


if __name__ == "__main__":
    main()
