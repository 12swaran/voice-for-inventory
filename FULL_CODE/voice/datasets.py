"""Dataset validation, safe ZIP extraction, and isolated artifact processing."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from typing import Any, Callable
import zipfile

import pandas as pd

from emerging.data import load_refs
from timestamps import local_time
from vos_classifier import load_engine
from vos_classifier.policy import validate_taxonomy

from .backend import build, validate, validate_labels

FULL_CODE = Path(__file__).resolve().parents[1]
ROOT = FULL_CODE.parent
REQUIRED_FILES = (
    "feedback.csv",
    "feedback_labels_train.csv",
    "store_master.csv",
    "issue_taxonomy.csv",
    "week_calendar.csv",
)


def resolve_original_data_dir() -> Path:
    """The official CSV files live in ROOT/data (see README)."""
    return ROOT / "data"


def original_artifacts_dir() -> Path:
    """Return the built-in default artifacts directory under FULL_CODE."""
    return FULL_CODE / "artifacts"


def datasets_root() -> Path:
    """Return root directory for uploaded/processed datasets, honouring VOS_DATASETS_DIR."""
    env = os.environ.get("VOS_DATASETS_DIR", "").strip()
    if env:
        return Path(env)
    return FULL_CODE / "local_state" / "datasets"


def _slugify(value: str, *, default: str = "dataset") -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", (value or "").strip().lower()).strip("-_")
    slug = slug[:40].strip("-_")
    return slug or default


def _hash_dataset_dir(data_dir: Path) -> str:
    h = hashlib.sha256()
    for name in sorted(REQUIRED_FILES):
        p = data_dir / name
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()[:12]


def _format_audit_messages(entries: list[dict[str, Any]]) -> list[str]:
    msgs: list[str] = []
    for entry in entries:
        scope = entry.get("scope", "dataset")
        code = entry.get("code", "error")
        message = entry.get("message", str(entry))
        msgs.append(f"[{scope}:{code}] {message}")
    return msgs


def validate_dataset_dir(data_dir: str | Path) -> dict[str, Any]:
    """Strictly validate a dataset folder without falling back to data/."""
    d = Path(data_dir)
    resolved = str(d.resolve())
    errors: list[str] = []
    warnings: list[str] = []
    files: list[dict[str, Any]] = []
    preview = pd.DataFrame()
    summary: dict[str, Any] = {}
    dataset_hash = ""

    if not d.is_dir():
        return {
            "ok": False,
            "data_dir": resolved,
            "dataset_hash": "",
            "errors": [f"Dataset directory does not exist: {d}"],
            "warnings": [],
            "summary": {},
            "files": [],
            "preview": preview,
        }

    all_present = True
    for name in REQUIRED_FILES:
        p = d / name
        exists = p.is_file()
        size_bytes = int(p.stat().st_size) if exists else 0
        non_empty = exists and size_bytes > 0
        if not exists:
            errors.append(f"Missing required file: {name}")
            all_present = False
        elif not non_empty:
            errors.append(f"Required file is empty: {name}")
            all_present = False
        files.append(
            {
                "name": name,
                "exists": exists,
                "non_empty": non_empty,
                "size_bytes": size_bytes,
                "rows": None,
            }
        )

    if not all_present:
        return {
            "ok": False,
            "data_dir": resolved,
            "dataset_hash": "",
            "errors": errors,
            "warnings": warnings,
            "summary": summary,
            "files": files,
            "preview": preview,
        }

    dataset_hash = _hash_dataset_dir(d)

    try:
        refs = load_refs(d)
        fb = pd.read_csv(d / "feedback.csv", dtype={"store_id": str})
        labels = pd.read_csv(d / "feedback_labels_train.csv")
    except Exception as exc:
        return {
            "ok": False,
            "data_dir": resolved,
            "dataset_hash": dataset_hash,
            "errors": [f"Failed to read dataset CSVs: {type(exc).__name__}: {exc}"],
            "warnings": warnings,
            "summary": summary,
            "files": files,
            "preview": preview,
        }

    row_counts = {
        "feedback.csv": int(len(fb)),
        "feedback_labels_train.csv": int(len(labels)),
        "store_master.csv": int(len(refs["store_master"])),
        "issue_taxonomy.csv": int(len(refs["taxonomy"])),
        "week_calendar.csv": int(len(refs["calendar"])),
    }
    for entry in files:
        entry["rows"] = row_counts.get(entry["name"])

    preview = fb.head(5).copy()

    if fb.empty:
        errors.append("feedback.csv has 0 rows")
    if labels.empty:
        errors.append("feedback_labels_train.csv has 0 rows")
    if refs["store_master"].empty:
        errors.append("store_master.csv has 0 rows")
    if refs["calendar"].empty:
        errors.append("week_calendar.csv has 0 rows")

    fb_audit = validate(fb, refs, strict=False)
    lbl_audit = validate_labels(labels, fb, refs)

    errors.extend(_format_audit_messages(fb_audit.get("errors", [])))
    errors.extend(_format_audit_messages(lbl_audit.get("errors", [])))
    warnings.extend(_format_audit_messages(fb_audit.get("warnings", [])))

    try:
        eng = load_engine()
        expected_ids = getattr(getattr(eng.clf, "m_issue", None), "classes_", None)
        validate_taxonomy(refs["taxonomy"], expected_issue_ids=expected_ids, require_routing_cols=True)
    except Exception as exc:
        errors.append(f"[taxonomy:compatibility] {exc}")

    created_parsed = local_time(fb["created_at"], errors="coerce") if "created_at" in fb.columns else pd.Series(dtype="datetime64[ns]")
    valid_dates = created_parsed.dropna() if not created_parsed.empty else created_parsed
    summary = {
        "rows": int(len(fb)),
        "feedback_rows": int(len(fb)),
        "label_rows": int(len(labels)),
        "stores": int(len(refs["store_master"])),
        "issue_types": int(len(refs["taxonomy"])),
        "weeks": int(len(refs["calendar"])),
        "date_min": valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else "",
        "date_max": valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else "",
        "channels": sorted(fb["channel"].dropna().astype(str).unique().tolist()) if "channel" in fb.columns else [],
        "explicit_store_coverage_pct": fb_audit.get("join_checks", {}).get("explicit_store_coverage_pct", 0.0),
        "missing_store": fb_audit.get("missing_store", 0),
        "invalid_store": fb_audit.get("invalid_store", 0),
        "out_of_calendar": fb_audit.get("out_of_calendar", 0),
    }

    return {
        "ok": len(errors) == 0,
        "data_dir": resolved,
        "dataset_hash": dataset_hash,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
        "files": files,
        "preview": preview,
    }


def _safe_zip_entries(zf: zipfile.ZipFile) -> dict[str, dict[str, zipfile.ZipInfo]]:
    """Validate every ZipInfo entry against traversal/symlinks and group files by directory."""
    by_dir: dict[str, dict[str, zipfile.ZipInfo]] = {}
    for info in zf.infolist():
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"ZIP archive contains unsafe symlink entry: {info.filename}")

        raw_norm = info.filename.replace("\\", "/")
        if raw_norm.startswith("/") or re.match(r"^[A-Za-z]:", raw_norm):
            raise ValueError(f"ZIP archive contains unsafe absolute path: {info.filename}")
        raw_parts = raw_norm.split("/")
        if ".." in raw_parts:
            raise ValueError(f"ZIP archive contains unsafe path traversal: {info.filename}")

        parts = [p for p in raw_parts if p and p != "."]
        if not parts:
            continue
        if "__MACOSX" in parts or parts[-1] == ".DS_Store" or parts[-1].startswith("._"):
            continue
        if info.is_dir():
            continue

        rel_posix = "/".join(parts)
        pure = PurePosixPath(rel_posix)
        parent = "" if pure.parent == PurePosixPath(".") else pure.parent.as_posix()
        by_dir.setdefault(parent, {})[pure.name] = info
    return by_dir


def extract_dataset_zip(zip_bytes: bytes, filename: str) -> Path:
    """Safely extract a dataset ZIP (root or single subfolder) into datasets_root()/uploads/."""
    if not zip_bytes:
        raise ValueError("Uploaded ZIP file is empty")

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            by_dir = _safe_zip_entries(zf)
            required_set = set(REQUIRED_FILES)
            candidate_dirs = [d for d in by_dir if d == "" or "/" not in d]
            complete_dirs = [d for d in candidate_dirs if required_set.issubset(by_dir[d])]

            if len(complete_dirs) > 1:
                raise ValueError(
                    f"ZIP archive contains multiple dataset directories ({sorted(complete_dirs)}); expected only one"
                )

            if not complete_dirs:
                best_dir = max(
                    candidate_dirs,
                    key=lambda d: len(required_set & set(by_dir[d])),
                    default=None,
                )
                present = set(by_dir[best_dir]) if best_dir is not None else set()
                missing = [f for f in REQUIRED_FILES if f not in present]
                raise ValueError(f"ZIP archive is missing required dataset file(s): {missing}")

            matched_dir = complete_dirs[0]
            short_hash = hashlib.sha256(zip_bytes).hexdigest()[:12]
            slug = _slugify(Path(filename).stem, default="dataset")
            dest_dir = datasets_root() / "uploads" / f"{slug}_{short_hash}"

            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_resolved = dest_dir.resolve()

            for fname, info in sorted(by_dir[matched_dir].items()):
                if fname not in required_set and not fname.lower().endswith(".csv"):
                    continue
                target = (dest_dir / fname).resolve()
                if target.parent != dest_resolved:
                    raise ValueError(f"Refusing to extract outside upload directory: {fname}")
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP archive: {exc}") from exc

    return dest_dir


def process_dataset(
    data_dir: str | Path,
    *,
    dataset_name: str,
    is_original: bool = False,
    progress_cb: Callable[[float, str], Any] | None = None,
) -> dict[str, Any]:
    """Validate and build isolated analytical artifacts for a dataset directory."""
    t0 = time.perf_counter()

    def _notify(fraction: float, message: str) -> None:
        if progress_cb is not None:
            progress_cb(fraction, message)

    _notify(0.10, "Validating dataset CSVs and taxonomy...")
    validation = validate_dataset_dir(data_dir)
    if not validation["ok"]:
        raise ValueError("; ".join(validation["errors"]))

    clean_name = (dataset_name or "").strip() or Path(data_dir).name or "Dataset"
    slug = _slugify(clean_name, default="dataset")
    dataset_hash = validation["dataset_hash"]
    dataset_key = f"{slug}_{dataset_hash}"
    out_dir = datasets_root() / dataset_key / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    audit = build(
        data_dir,
        out_dir,
        write_submission=False,
        write_html=True,
        write_pdf=True,
        progress_cb=lambda fraction, message: _notify(0.15 + 0.80 * fraction, message),
    )

    _notify(0.97, "Writing dataset metadata...")
    build_seconds = round(float(audit.get("build_seconds", time.perf_counter() - t0)), 3)
    meta = {
        "dataset_key": dataset_key,
        "dataset_name": clean_name,
        "source_dir": validation["data_dir"],
        "artifacts_dir": str(out_dir.resolve()),
        "dataset_hash": dataset_hash,
        "is_original": bool(is_original),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_seconds": build_seconds,
        "rows": int(audit.get("rows", validation["summary"].get("rows", 0))),
        "flags": int(audit.get("flags", 0)),
        "reports": audit.get("reports", {}),
        "summary": validation["summary"],
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    _notify(1.00, "Dataset ready")
    return {
        "dataset_key": dataset_key,
        "dataset_name": clean_name,
        "source_dir": validation["data_dir"],
        "artifacts_dir": str(out_dir.resolve()),
        "dataset_hash": dataset_hash,
        "is_original": bool(is_original),
        "build_seconds": build_seconds,
        "audit": audit,
    }


def list_processed_datasets() -> list[dict[str, Any]]:
    """Datasets already built on this computer (newest first), so switching back does not need a rebuild."""
    found = []
    for meta_path in datasets_root().glob("*/artifacts/dataset_meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # detector_trace.csv is written by the current builder; older builds must be processed again.
        if (meta_path.parent / "feedback_enriched.csv").is_file() and (meta_path.parent / "detector_trace.csv").is_file():
            found.append({**meta, "artifacts_dir": str(meta_path.parent.resolve())})
    return sorted(found, key=lambda d: str(d.get("created_at", "")), reverse=True)
