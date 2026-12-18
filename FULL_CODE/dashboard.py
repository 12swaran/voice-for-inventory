"""Launch Streamlit with the dashboard's explicit accessible light theme."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

THEME_ARGS = [
    "--theme.base",
    "light",
    "--theme.primaryColor",
    "#006f66",
    "--theme.backgroundColor",
    "#f8f8f3",
    "--theme.secondaryBackgroundColor",
    "#ffffff",
    "--theme.textColor",
    "#102f32",
]


def build_launch_command(extra_args: list[str] | None = None) -> list[str]:
    """Return the Streamlit launch command with explicit light-theme flags."""
    app = Path(__file__).with_name("app.py")
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        *THEME_ARGS,
        *(extra_args or []),
    ]


if __name__ == "__main__":
    raise SystemExit(subprocess.call(build_launch_command(sys.argv[1:])))
