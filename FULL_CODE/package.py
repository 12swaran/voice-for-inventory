"""Build and verify a deterministic competition archive without datasets or local state."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = "FULL_CODE/docs/PACKAGE_MANIFEST.json"
DETERMINISTIC_DATE_TIME = (2026, 1, 1, 0, 0, 0)

ALLOWED_TOP_LEVEL = {"README.md", ".gitignore", "LICENSE", "submission", "FULL_CODE"}
EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "local_state",
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "artifacts",
    "dist",
    "dist-ssr",
    "build",
    "coverage",
    ".cache",
    ".idea",
    ".vscode",
    ".claude",
    "data",
    "original",
    "research",
    "models",
    "work",
}
# Folders left out by their full path (a folder with the same name elsewhere, such as web/src/components, is kept).
EXCLUDED_PATHS = {
    ("FULL_CODE", "trained_models", "components"),
    ("FULL_CODE", "docs", "design"),
    ("FULL_CODE", "web", "src", "assets", "hero.png"),
}
EXCLUDED_NAMES = {
    "JUDGE_UX_PROMPT.md",
    "WHATSAPP_PROGRESS.md",
    "MODEL_REUSE_AUDIT.md",
    "log_make_submission.txt",
    "log_leakage_tests.txt",
    "offline_test_log.txt",
    "feedback_enriched.csv",
    "predictions_detailed.csv",
    "incidents.csv",
    "PACKAGE_MANIFEST.json",
    ".DS_Store",
    "Thumbs.db",
    ".env",
    # Prohibited official pack CSVs (must never be bundled into FULL_CODE or submission)
    "feedback.csv",
    "feedback_labels_train.csv",
    "emerging_incidents_train.csv",
    "store_master.csv",
    "issue_taxonomy.csv",
    "taxonomy.csv",  # build-time copy of issue_taxonomy.csv in artifacts/
    "week_calendar.csv",
}
EXCLUDED_SUFFIXES = {
    ".sqlite",
    ".sqlite3",
    ".db",
    ".db-wal",
    ".db-shm",
    ".wal",
    ".shm",
    ".log",
    ".zip",
    ".pyc",
    ".pyo",
    ".tmp",
    ".tsbuildinfo",
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".jks",
    ".bak",
    ".local",
}
REQUIRED = {
    "README.md",
    "submission/R5_predictions.csv",
    "submission/R5_emerging_flags.csv",
    "submission/detector_cmd.txt",
    "FULL_CODE/detect.py",
    "FULL_CODE/api/main.py",
    ".gitignore",
    "FULL_CODE/.env.example",
    "FULL_CODE/build.py",
    "FULL_CODE/prepare.py",
    "FULL_CODE/dataset_contract.py",
    "FULL_CODE/dashboard.py",
    "FULL_CODE/evaluate.py",
    "FULL_CODE/make_submission.py",
    "FULL_CODE/requirements.txt",
    "FULL_CODE/requirements-runtime.txt",
    "FULL_CODE/web/package.json",
    "FULL_CODE/web/package-lock.json",
    "FULL_CODE/web/index.html",
    "FULL_CODE/web/src/main.tsx",
    "FULL_CODE/web/src/App.tsx",
    "FULL_CODE/tests/test_compliance.py",
    "FULL_CODE/trained_models/vos_tfidf_v1.sha256",
    "FULL_CODE/trained_models/vos_tfidf_v1.joblib",
}


def _is_excluded(rel: Path) -> bool:
    if not rel.parts or rel.parts[0] not in ALLOWED_TOP_LEVEL:
        return True
    if ".." in rel.parts or "\\" in str(rel.as_posix()):
        return True
    if rel.parts[0] == "submission" and rel.as_posix() not in REQUIRED:
        return True
    if any(part in EXCLUDED_PARTS for part in rel.parts):
        return True
    if any(rel.parts[: len(p)] == p for p in EXCLUDED_PATHS):
        return True
    name = rel.name
    if name in EXCLUDED_NAMES or (name.startswith(".env.") and rel.as_posix() != "FULL_CODE/.env.example"):
        return True
    if rel.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def _collect_files(source_root: Path) -> dict[str, bytes]:
    candidates: list[Path] = [
        source_root / "README.md",
        source_root / ".gitignore",
        source_root / "LICENSE",
    ]
    sub_dir = source_root / "submission"
    if sub_dir.is_dir():
        candidates.extend(sorted(sub_dir.rglob("*")))
    code_dir = source_root / "FULL_CODE"
    if code_dir.is_dir():
        candidates.extend(sorted(code_dir.rglob("*")))

    files: dict[str, bytes] = {}
    for p in candidates:
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(source_root)
        if _is_excluded(rel):
            continue
        files[rel.as_posix()] = p.read_bytes()
    return files


def _run_git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed in {root}: {detail}")
    return proc.stdout.strip()


def _clone_clean_head(root: Path, dest: Path, *, require_clean: bool = False) -> Path:
    root_resolved = root.resolve()
    inside = _run_git(root_resolved, "rev-parse", "--is-inside-work-tree")
    if inside != "true":
        raise RuntimeError(f"{root} is not inside a git work tree")
    _run_git(root_resolved, "rev-parse", "--verify", "HEAD")
    if require_clean:
        dirty = _run_git(root_resolved, "status", "--porcelain")
        if dirty:
            raise RuntimeError(f"Git working tree is not clean:\n{dirty}")
    toplevel = Path(_run_git(root_resolved, "rev-parse", "--show-toplevel")).resolve()
    rel_sub = root_resolved.relative_to(toplevel)

    clone_dir = dest / "repo"
    proc = subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            "--no-hardlinks",
            "-c",
            "core.autocrlf=false",
            str(toplevel),
            str(clone_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git clone failed for {toplevel}: {detail}")
    return clone_dir / rel_sub


def verify_archive(zip_path: str | Path) -> dict[str, object]:
    """Verify required files, strict exclusions, deterministic metadata, and SHA-256 manifest."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise ValueError(f"Archive not found: {zp}")
    with zipfile.ZipFile(zp, "r") as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(names) != len(set(names)):
            raise ValueError("Archive contains duplicate file entries")

        name_set = set(names)
        missing = REQUIRED - name_set
        if missing:
            raise ValueError(f"Archive missing required files: {sorted(missing)}")
        if MANIFEST_PATH not in name_set:
            raise ValueError(f"Archive missing digest manifest: {MANIFEST_PATH}")

        for info in infos:
            rel = Path(info.filename)
            if info.filename == MANIFEST_PATH:
                pass
            elif _is_excluded(rel):
                raise ValueError(f"Archive contains excluded/prohibited path: {info.filename}")
            if info.date_time != DETERMINISTIC_DATE_TIME:
                raise ValueError(f"Non-deterministic timestamp on {info.filename}: {info.date_time}")

        manifest = json.loads(z.read(MANIFEST_PATH).decode("utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("PACKAGE_MANIFEST.json must be a JSON object")

        expected_keys = name_set - {MANIFEST_PATH}
        if set(manifest.keys()) != expected_keys:
            extra = sorted(set(manifest.keys()) - expected_keys)
            unlisted = sorted(expected_keys - set(manifest.keys()))
            raise ValueError(f"Manifest key mismatch (extra={extra}, unlisted={unlisted})")

        total_bytes = 0
        for name in sorted(expected_keys):
            payload = z.read(name)
            total_bytes += len(payload)
            if name == "FULL_CODE/.env.example":
                for line in payload.decode("utf-8").splitlines():
                    key, separator, value = line.partition("=")
                    if not separator or key.lstrip().startswith("#"):
                        continue
                    if key.strip() not in {"WHATSAPP_ENABLED", "WHATSAPP_DEMO_MODE", "WHATSAPP_API_VERSION"} and value.strip():
                        raise ValueError("The environment template must have blank credentials")
            actual_hash = hashlib.sha256(payload).hexdigest()
            if manifest[name] != actual_hash:
                raise ValueError(f"SHA-256 mismatch in manifest for {name}")

    return {
        "archive": str(zp),
        "file_count": len(names),
        "manifest_entries": len(manifest),
        "total_uncompressed_bytes": total_bytes,
        "ok": True,
    }


def package(
    team_id: str = "ZE26R32",
    root: str | Path = ROOT,
    *,
    from_git: bool = False,
    require_clean: bool = False,
    out_path: str | Path | None = None,
) -> Path:
    """Create and verify `<team_id>_RT05.zip` deterministically."""
    root_dir = Path(root)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", team_id):
        raise ValueError("Team ID must contain only letters, numbers, hyphens or underscores")

    if from_git:
        with tempfile.TemporaryDirectory(prefix="vos_git_pkg_") as td:
            clean_root = _clone_clean_head(root_dir, Path(td), require_clean=require_clean)
            files = _collect_files(clean_root)
    else:
        files = _collect_files(root_dir)

    missing = REQUIRED - set(files)
    if missing:
        raise ValueError(f"Missing required package files: {sorted(missing)}")

    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    files[MANIFEST_PATH] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    if out_path is None:
        out = root_dir / f"{team_id}_RT05.zip"
    else:
        candidate_out = Path(out_path)
        out = candidate_out / f"{team_id}_RT05.zip" if candidate_out.is_dir() else candidate_out
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp_out = out.with_name(f".{out.name}.tmp")
    try:
        with zipfile.ZipFile(tmp_out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(name, date_time=DETERMINISTIC_DATE_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                z.writestr(info, data)
        verify_archive(tmp_out)
        tmp_out.replace(out)
    finally:
        if tmp_out.exists():
            tmp_out.unlink()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and verify deterministic R5 competition archive.")
    ap.add_argument(
        "--team-id", default="ZE26R32", help="Registered team ID for <teamID>_RT05.zip (default: ZE26R32)"
    )
    ap.add_argument("--root", default=str(ROOT), help="Project root directory")
    ap.add_argument("--out", default=None, help="Optional output ZIP path or directory")
    ap.add_argument(
        "--from-git",
        action="store_true",
        help="Clone committed HEAD to a temp directory and package committed files only",
    )
    ap.add_argument(
        "--require-clean",
        action="store_true",
        help="With --from-git, fail if the working tree has uncommitted changes",
    )
    ap.add_argument("--verify-only", default=None, help="Verify an existing ZIP archive without creating one")
    args = ap.parse_args()

    if args.verify_only:
        print(json.dumps(verify_archive(args.verify_only), indent=2))
        return

    out = package(
        args.team_id,
        args.root,
        from_git=args.from_git,
        require_clean=args.require_clean,
        out_path=args.out,
    )
    print(out)


if __name__ == "__main__":
    main()
