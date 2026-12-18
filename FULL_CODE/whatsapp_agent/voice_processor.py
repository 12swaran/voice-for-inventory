"""Optional: turns a manager's WhatsApp voice note into text on this computer with whisper.cpp (no cloud).

Needs ffmpeg (WhatsApp sends Ogg/Opus; whisper.cpp wants 16 kHz WAV), the whisper.cpp program (whisper-cli) and a model
file named by WHATSAPP_WHISPER_MODEL. If any is missing, available() is False and the manager is asked to type instead.
The audio is kept only in a temporary folder that is deleted straight after.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from voice.assistant import setting

TIMEOUT = 120
EXT = {"audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/mp4": ".m4a", "audio/aac": ".aac", "audio/amr": ".amr"}


class Unavailable(Exception):
    pass


def _whisper() -> str | None:
    return setting("WHATSAPP_WHISPER_BIN") or shutil.which("whisper-cli") or shutil.which("whisper-cpp")


def _model() -> Path | None:
    p = setting("WHATSAPP_WHISPER_MODEL")
    return Path(p).expanduser() if p and Path(p).expanduser().is_file() else None


def available() -> bool:
    return bool(shutil.which("ffmpeg") and _whisper() and _model())


def status() -> dict:
    return {"ffmpeg": bool(shutil.which("ffmpeg")), "whisper": bool(_whisper()), "model": bool(_model()), "ready": available()}


def transcribe(data: bytes, mime: str) -> str:
    if not available():
        raise Unavailable("voice notes are not set up")
    with tempfile.TemporaryDirectory(prefix="saffron_voice_") as tmp:
        src = Path(tmp) / f"note{EXT.get(mime, '.ogg')}"
        wav = Path(tmp) / "note.wav"
        src.write_bytes(data)
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(wav)],
                           check=True, timeout=TIMEOUT, capture_output=True)
            out = subprocess.run([_whisper(), "-m", str(_model()), "-f", str(wav), "-nt", "-np", "-l", "auto"],
                                 check=True, timeout=TIMEOUT, capture_output=True, text=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise Unavailable("the voice note could not be converted") from exc
    return " ".join(out.stdout.split())[:1500]
