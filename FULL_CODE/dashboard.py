"""Start the Zenvo website and open it in the browser.

The Python server (api/main.py) serves both the finished pages in web/dist and the data they show, at one address on this
computer only. Run python FULL_CODE/prepare.py first to build the site and reports.

    python FULL_CODE/dashboard.py              # opens http://127.0.0.1:8600
    python FULL_CODE/dashboard.py --no-browser
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
import webbrowser

URL = "http://127.0.0.1:8600"


def build_launch_command() -> list[str]:
    """The command that starts the website's server with this Python."""
    return [sys.executable, str(Path(__file__).resolve().parent / "api" / "main.py")]


if __name__ == "__main__":
    if not (Path(__file__).resolve().parent / "web" / "dist" / "index.html").is_file():
        raise SystemExit("Website missing. Follow the README and run python FULL_CODE/prepare.py first.")
    if "--no-browser" not in sys.argv[1:]:
        threading.Timer(2.0, webbrowser.open, [URL]).start()
    try:
        raise SystemExit(subprocess.call(build_launch_command()))
    except KeyboardInterrupt:
        raise SystemExit(0)
