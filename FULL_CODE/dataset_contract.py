"""Separate dashboard inputs from the public benchmark. No detector logic lives here."""
from __future__ import annotations

import hashlib
from pathlib import Path

REQUIRED_FILES = (
    "feedback.csv",
    "feedback_labels_train.csv",
    "store_master.csv",
    "issue_taxonomy.csv",
    "week_calendar.csv",
)
INCIDENTS = "emerging_incidents_train.csv"
PACK_FILES = (*REQUIRED_FILES, INCIDENTS)

# Public evaluator only. Its fixed submission IDs and calendar apply to this pack alone.
# SHA-256 over the six published CSVs in filename order with LF line endings.
PUBLIC_INPUT_DIGEST = "a24dfbd4649ce04c27beb8b5e45ff14f2d85e79f904efb4938a018a7368bce74"


def missing_inputs(folder: Path) -> list[str]:
    return [name for name in REQUIRED_FILES if not (folder / name).is_file()]


def is_public_pack(folder: Path) -> bool:
    if missing_inputs(folder) or not (folder / INCIDENTS).is_file():
        return False
    digest = hashlib.sha256()
    for name in sorted(PACK_FILES):
        digest.update((folder / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest() == PUBLIC_INPUT_DIGEST
