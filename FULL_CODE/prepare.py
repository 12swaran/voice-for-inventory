"""Prepare a source-only Zenvo checkout without overwriting competition outputs."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
DATA = ROOT / "data"
PACK_URL = "https://www.zenith2k26.tech/packs/R5_Voice_of_Store_Engine.zip"
PACK_SHA256 = "39bdaa32c5b3e798798f76adbb3190872c8f3590e75e92f9f9d40fc8e07e8b2b"
FILES = (
    "feedback.csv",
    "feedback_labels_train.csv",
    "store_master.csv",
    "issue_taxonomy.csv",
    "week_calendar.csv",
    "emerging_incidents_train.csv",
)


def install_data(payload: bytes, target: Path) -> None:
    """Read only the six named CSVs from the published pack. Never replace existing data."""
    if hashlib.sha256(payload).hexdigest() != PACK_SHA256:
        raise ValueError(
            "Unexpected RT-05 pack checksum. Check the official download or supply data/ manually."
        )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        tables = {name: archive.read("R5_Voice_of_Store_Engine/data/" + name) for name in FILES}
    target.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        path = target / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Refusing to replace {path}. Use a fresh project directory.")
    for name, content in tables.items():
        path = target / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)


def build_web() -> None:
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("Install Node.js 22.22+ and npm, or use --no-web for CLI evaluation.")
    for args in (["ci", "--no-audit", "--no-fund"], ["run", "build"]):
        subprocess.run([npm, *args], cwd=CODE / "web", check=True)


def evaluate_submission() -> None:
    """Run the unchanged public evaluator on the files in submission/."""
    (CODE / "artifacts").mkdir(exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "FULL_CODE/evaluate.py",
            "--submission",
            "submission/R5_predictions.csv",
            "--truth",
            "data/feedback_labels_train.csv",
            "--flags",
            "submission/R5_emerging_flags.csv",
            "--feedback",
            "data/feedback.csv",
            "--stores",
            "data/store_master.csv",
            "--incidents",
            "data/emerging_incidents_train.csv",
            "--out",
            "FULL_CODE/artifacts/score.json",
        ],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--download", action="store_true", help="Download and verify the official synthetic pack"
    )
    source.add_argument("--pack", type=Path, help="Path to the original R5_Voice_of_Store_Engine.zip")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-web", action="store_true", help="Score and build reports without Node.js")
    mode.add_argument(
        "--score-only", action="store_true", help="Score the submitted CSVs without building reports or UI"
    )
    args = parser.parse_args()
    try:
        if args.download:
            import requests

            try:
                response = requests.get(PACK_URL, timeout=45)
                response.raise_for_status()
            except requests.RequestException as exc:
                parser.error(f"Could not fetch the pack ({exc}). Use --pack or copy the six CSVs into data/.")
            install_data(response.content, DATA)
        elif args.pack:
            install_data(args.pack.read_bytes(), DATA)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    missing = [name for name in FILES if not (DATA / name).is_file()]
    if missing:
        parser.error(f"Missing from data/: {', '.join(missing)}. Use --download or --pack PATH.")
    evaluate_submission()
    if args.score_only:
        return
    if not args.no_web:
        build_web()
    print("Building regional briefs and appendices. This can take a few minutes.", flush=True)
    subprocess.run(
        [sys.executable, "FULL_CODE/build.py", "--data", "data", "--no-submission"], cwd=ROOT, check=True
    )
    if not args.no_web:
        print("Ready. Run python FULL_CODE/dashboard.py")


if __name__ == "__main__":
    main()
