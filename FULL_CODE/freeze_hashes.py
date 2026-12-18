"""Record or check the SHA-256 of files that must not change by accident.

    python FULL_CODE/freeze_hashes.py            # check; exit code 1 and a list if something changed
    python FULL_CODE/freeze_hashes.py --write    # deliberate: record the current files after an intended change

`evaluate.py` is special: its hash is the official pack's copy and --write refuses to replace it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

FULL_CODE = Path(__file__).resolve().parent
MANIFEST = FULL_CODE / "docs" / "FROZEN_HASHES.json"
OFFICIAL_EVALUATE_SHA256 = "9735dc40de9246fb9c3f7ce99f467de228518d5277f6859b95251a51200aaf1e"


def frozen_files() -> list[Path]:
    return [FULL_CODE / "detect.py", FULL_CODE / "evaluate.py", FULL_CODE / "trained_models" / "vos_tfidf_v1.joblib",
            FULL_CODE / "configs" / "detector.json", FULL_CODE / "settings.py", FULL_CODE / "timestamps.py",
            *sorted((FULL_CODE / "emerging").glob("*.py"))]


def current() -> dict[str, str]:
    return {p.relative_to(FULL_CODE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen_files()}


def differences() -> list[str]:
    want, have = json.loads(MANIFEST.read_text(encoding="utf-8")), current()
    out = [f"{k}: changed" for k in have if k in want and want[k] != have[k]]
    out += [f"{k}: not in the manifest" for k in have if k not in want] + [f"{k}: missing" for k in want if k not in have]
    if have["evaluate.py"] != OFFICIAL_EVALUATE_SHA256:
        out.append("evaluate.py: not the official file")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    if ap.parse_args().write:
        if current()["evaluate.py"] != OFFICIAL_EVALUATE_SHA256:
            raise SystemExit("evaluate.py is not the official file; restore it before writing the manifest")
        MANIFEST.write_text(json.dumps(current(), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {MANIFEST}")
    diff = differences()
    print("\n".join(diff) if diff else f"ok: {len(current())} frozen files match")
    return 1 if diff else 0


if __name__ == "__main__":
    raise SystemExit(main())
