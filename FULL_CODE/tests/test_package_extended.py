"""Extended packaging tests: strict exclusions, manifest integrity, --from-git clean-clone fixture, and verification."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

FULL_CODE = Path(__file__).resolve().parents[1]
if str(FULL_CODE) not in sys.path:
    sys.path.insert(0, str(FULL_CODE))

from package import ALLOWED_TOP_LEVEL, MANIFEST_PATH, REQUIRED, package, verify_archive


def _write_minimal_tree(root: Path) -> None:
    for rel in REQUIRED:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"content:{rel}\n", encoding="utf-8")
    (root / ".gitignore").write_text(
        "data/\noriginal/\nresearch/\nmodels/\nwork/\n.venv/\n__pycache__/\n.pytest_cache/\n"
        "*.zip\n*.db\n*.sqlite\nFULL_CODE/local_state/\n"
        "FULL_CODE/artifacts/feedback_enriched.csv\nFULL_CODE/artifacts/predictions_detailed.csv\n",
        encoding="utf-8",
    )


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test Bot",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test Bot",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env
    )
    return proc.stdout.strip()


def test_package_exclusions_top_level_and_manifest_self_exclusion(tmp_path):
    _write_minimal_tree(tmp_path)
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (tmp_path / "PROJECT_STATUS.md").write_text("root status should not be at zip root\n", encoding="utf-8")
    (tmp_path / "FULL_CODE/docs/PROJECT_STATUS.md").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "FULL_CODE/docs/PROJECT_STATUS.md").write_text("docs status\n", encoding="utf-8")
    # Stale manifest on disk must not be hashed into itself.
    (tmp_path / MANIFEST_PATH).write_text('{"stale": "hash"}\n', encoding="utf-8")

    prohibited = [
        "data/feedback.csv",
        "original/README.md",
        "research/notes.md",
        "models/downloaded.bin",
        "work/weekly_flags/flags.csv",
        "FULL_CODE/local_state/workflow.db",
        "FULL_CODE/local_state/workflow.db-wal",
        "FULL_CODE/local_state/workflow.db-shm",
        "FULL_CODE/__pycache__/mod.cpython-312.pyc",
        "FULL_CODE/.pytest_cache/CACHEDIR.TAG",
        "FULL_CODE/trained_models/components/asset_store_master.csv",
        "FULL_CODE/artifacts/feedback_enriched.csv",
        "FULL_CODE/artifacts/predictions_detailed.csv",
        "FULL_CODE/feedback.csv",
        "FULL_CODE/issue_taxonomy.csv",
        "FULL_CODE/artifacts/taxonomy.csv",
        "FULL_CODE/.DS_Store",
        "FULL_CODE/debug.log",
        "FULL_CODE/.env.local",
        "FULL_CODE/.env",
        "FULL_CODE/private.key",
        "FULL_CODE/web/dist/index.html",
        "FULL_CODE/web/node_modules/react/index.js",
        "FULL_CODE/artifacts/reports/East.pdf",
        "submission/extra.csv",
    ]
    for rel in prohibited:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("prohibited\n", encoding="utf-8")

    # The competition requires all code in the ZIP, including the research scripts.
    (tmp_path / "FULL_CODE/experiments").mkdir(parents=True, exist_ok=True)
    (tmp_path / "FULL_CODE/experiments/exp.py").write_text("print(1)\n", encoding="utf-8")

    out = package("ALPHA_01", tmp_path)
    assert out == tmp_path / "ALPHA_01_RT05.zip"
    report = verify_archive(out)
    assert report["ok"] is True

    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert "LICENSE" in names
        assert "FULL_CODE/experiments/exp.py" in names
        assert "FULL_CODE/docs/PROJECT_STATUS.md" in names
        assert "PROJECT_STATUS.md" not in names
        assert all(Path(n).parts[0] in ALLOWED_TOP_LEVEL for n in names)
        for rel in prohibited:
            assert rel not in names
        manifest = json.loads(z.read(MANIFEST_PATH).decode("utf-8"))
        assert MANIFEST_PATH not in manifest
        assert set(manifest) == (names - {MANIFEST_PATH})
        assert all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in manifest.items())


def test_package_validation_and_custom_out_path(tmp_path):
    _write_minimal_tree(tmp_path)

    with pytest.raises(ValueError):
        package("../bad", tmp_path)
    with pytest.raises(ValueError):
        package("bad team", tmp_path)

    (tmp_path / "submission/detector_cmd.txt").unlink()
    with pytest.raises(ValueError, match="Missing required package files"):
        package("TEAM1", tmp_path)

    (tmp_path / "submission/detector_cmd.txt").write_text(
        "python FULL_CODE/detect.py --feedback {feedback} --as-of {asof} --out {out}\n"
    )
    custom_dir = tmp_path / "dist"
    custom_dir.mkdir()
    out_in_dir = package("TEAM1", tmp_path, out_path=custom_dir)
    assert out_in_dir == custom_dir / "TEAM1_RT05.zip"

    custom_file = tmp_path / "exports/custom_bundle.zip"
    out_file = package("TEAM1", tmp_path, out_path=custom_file)
    assert out_file == custom_file
    assert out_in_dir.read_bytes() == out_file.read_bytes()


def test_from_git_packages_committed_head_only_and_excludes_dirty_untracked(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _write_minimal_tree(repo)
    (repo / "FULL_CODE/docs/ARCHITECTURE.md").parent.mkdir(parents=True, exist_ok=True)
    (repo / "FULL_CODE/docs/ARCHITECTURE.md").write_text("# Architecture\n", encoding="utf-8")
    # Even if someone accidentally tracked a prohibited file, package.py still excludes it.
    (repo / "FULL_CODE/debug.log").write_text("log\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "Initial commit")

    committed_readme = (repo / "README.md").read_text(encoding="utf-8")

    # Add ignored local state/data plus uncommitted edits & untracked scratch code.
    (repo / "data").mkdir()
    (repo / "data/feedback.csv").write_text("raw,data\n", encoding="utf-8")
    (repo / "FULL_CODE/local_state").mkdir(parents=True)
    (repo / "FULL_CODE/local_state/workflow.db").write_bytes(b"SQLite format 3\x00")
    (repo / "FULL_CODE/artifacts").mkdir(parents=True)
    (repo / "FULL_CODE/artifacts/feedback_enriched.csv").write_text("enriched\n", encoding="utf-8")
    (repo / "FULL_CODE/untracked_scratch.py").write_text('print("scratch")\n', encoding="utf-8")
    (repo / "README.md").write_text("UNCOMMITTED DIRTY EDIT\n", encoding="utf-8")

    # --require-clean fails while uncommitted/untracked non-ignored files exist.
    with pytest.raises(RuntimeError, match="not clean"):
        package("GITTEAM", repo, from_git=True, require_clean=True, out_path=tmp_path / "fail.zip")

    out1 = package("GITTEAM", repo, from_git=True, out_path=tmp_path / "out1")
    out2 = package("GITTEAM", repo, from_git=True, out_path=tmp_path / "out2")
    assert out1.read_bytes() == out2.read_bytes()
    assert verify_archive(out1)["ok"] is True

    with zipfile.ZipFile(out1) as z:
        names = set(z.namelist())
        assert z.read("README.md").decode("utf-8") == committed_readme
        assert "FULL_CODE/docs/ARCHITECTURE.md" in names
        assert "FULL_CODE/untracked_scratch.py" not in names
        assert "FULL_CODE/debug.log" not in names
        assert "data/feedback.csv" not in names
        assert "FULL_CODE/local_state/workflow.db" not in names
        assert "FULL_CODE/artifacts/feedback_enriched.csv" not in names

    # Commit the README edit and remove untracked scratch; ignored data/local_state remain on disk.
    (repo / "FULL_CODE/untracked_scratch.py").unlink()
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "Update README")

    cli_out = tmp_path / "cli_clean/GITTEAM_RT05.zip"
    subprocess.run(
        [
            sys.executable,
            str(FULL_CODE / "package.py"),
            "--team-id",
            "GITTEAM",
            "--root",
            str(repo),
            "--from-git",
            "--require-clean",
            "--out",
            str(cli_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with zipfile.ZipFile(cli_out) as z:
        assert z.read("README.md").decode("utf-8") == "UNCOMMITTED DIRTY EDIT\n"


def test_from_git_fails_without_git_repo(tmp_path):
    _write_minimal_tree(tmp_path)
    with pytest.raises(RuntimeError):
        package("NOGIT", tmp_path, from_git=True)
    assert not (tmp_path / ".git").exists()


def test_verify_archive_detects_tampering_and_prohibited_entries(tmp_path):
    _write_minimal_tree(tmp_path)
    good = package("VERIFY", tmp_path)

    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "README.md":
                data = b"tampered readme\n"
            zout.writestr(info, data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_archive(tampered)

    prohibited_zip = tmp_path / "prohibited.zip"
    with (
        zipfile.ZipFile(good, "r") as zin,
        zipfile.ZipFile(prohibited_zip, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        info = zipfile.ZipInfo("data/feedback.csv", date_time=(2026, 1, 1, 0, 0, 0))
        zout.writestr(info, b"secret,data\n")
    with pytest.raises(ValueError, match="excluded/prohibited"):
        verify_archive(prohibited_zip)


def test_setup_only_reads_expected_csv_files_and_protects_existing_data(tmp_path, monkeypatch):
    import io

    import prepare

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as pack:
        for name in prepare.FILES:
            pack.writestr("R5_Voice_of_Store_Engine/data/" + name, name)
        pack.writestr("../unexpected.txt", "ignored")
    content = buffer.getvalue()
    target = tmp_path / "data"
    monkeypatch.setattr(prepare, "PACK_SHA256", hashlib.sha256(content).hexdigest())
    with pytest.raises(ValueError, match="checksum"):
        prepare.install_data(content + b"changed", target)
    assert not target.exists()
    prepare.install_data(content, target)
    assert {p.name for p in target.iterdir()} == set(prepare.FILES)
    assert not (tmp_path / "unexpected.txt").exists()
    feedback = target / "feedback.csv"
    feedback.write_text("local")
    with pytest.raises(ValueError, match="Refusing to replace"):
        prepare.install_data(content, target)
    assert feedback.read_text() == "local"
