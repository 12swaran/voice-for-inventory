"""Prepare a source-only Zenvo checkout without overwriting competition outputs."""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from dataset_contract import PACK_FILES as FILES
from dataset_contract import is_public_pack, missing_inputs

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
DATA = ROOT / "data"
PACK_URL = "https://www.zenith2k26.tech/packs/R5_Voice_of_Store_Engine.zip"
PACK_SHA256 = "39bdaa32c5b3e798798f76adbb3190872c8f3590e75e92f9f9d40fc8e07e8b2b"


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
    source.add_argument("--data", type=Path, help="Use an evaluator folder directly without copying its files")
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
    folder = (args.data or DATA).resolve()
    try:
        if args.download and not missing_inputs(DATA):
            print("Using the five existing dashboard inputs in data/. No download needed.")
        elif args.download:
            import requests

            try:
                response = requests.get(PACK_URL, timeout=45)
                response.raise_for_status()
            except requests.RequestException as exc:
                parser.error(f"Could not fetch the pack ({exc}). Use --pack or supply five dashboard CSVs in data/.")
            install_data(response.content, DATA)
        elif args.pack:
            install_data(args.pack.read_bytes(), DATA)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    missing = missing_inputs(folder)
    if missing:
        parser.error(f"Missing from {folder}: {', '.join(missing)}. Provide all five inputs or use --download.")

    default = folder == DATA.resolve()
    benchmark = default and is_public_pack(folder)
    if args.score_only and not benchmark:
        parser.error("Scoring the fixed submission requires the original six public files in data/.")
    if benchmark:
        evaluate_submission()
    else:
        if default:
            # A previous run may have scored the original data before the folder changed.
            (CODE / "artifacts" / "score.json").unlink(missing_ok=True)
        print("Public scoring skipped. It requires the original six public files in data/.")
    if args.score_only:
        return
    if not args.no_web:
        build_web()
    print("Building regional briefs and appendices. This can take a few minutes.", flush=True)
    from voice.dashboard_data import set_active_dataset

    if default:
        subprocess.run(
            [sys.executable, "FULL_CODE/build.py", "--data", str(folder), "--no-submission"],
            cwd=ROOT, check=True,
        )
        set_active_dataset(None)
    else:
        from voice.datasets import process_dataset
        try:
            meta = process_dataset(folder, dataset_name=folder.name)
        except ValueError as exc:
            parser.error(str(exc))
        set_active_dataset(meta)
    if not args.no_web:
        print("Ready. Run python FULL_CODE/dashboard.py")


if __name__ == "__main__":
    main()
