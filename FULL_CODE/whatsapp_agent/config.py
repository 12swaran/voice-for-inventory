"""Settings for SAFFRON Dispatch, read from the environment or the private FULL_CODE/.env file (never from the browser).

Secrets (the access token and the app secret) are only ever used in request headers and signature checks. They are
never returned by the API, written to the database or logged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from voice.assistant import setting

STATE_DIR = Path(__file__).resolve().parents[1] / "local_state"     # git-ignored and left out of the competition ZIP
GRAPH_URL = "https://graph.facebook.com"
DEFAULT_API_VERSION = "v23.0"
SERVICE_WINDOW_HOURS = 24
WINDOW_CLOSED = "Please send Hi SAFFRON from the verified WhatsApp number to reopen the demo conversation."


def _flag(name: str, default: bool) -> bool:
    value = setting(name).strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def digits(number: str) -> str:
    """A phone number as WhatsApp wants it: country code and digits, nothing else."""
    return re.sub(r"\D", "", number or "")


def mask(number: str) -> str:
    d = digits(number)
    if len(d) < 6:
        return "not set" if not d else "•" * len(d)
    return f"+{d[:2]} {'•' * (len(d) - 6)}{d[-4:]}"


@dataclass(frozen=True)
class Settings:
    access_token: str = ""
    phone_number_id: str = ""
    business_account_id: str = ""
    app_secret: str = ""
    verify_token: str = ""
    api_version: str = DEFAULT_API_VERSION
    enabled: bool = False
    demo_mode: bool = True
    demo_number: str = ""
    allowed_numbers: tuple[str, ...] = field(default_factory=tuple)
    ai_enabled: bool = False
    scheduler_enabled: bool = False
    timezone: str = "Asia/Kolkata"
    report_day: str = "monday"
    report_hour: int = 8

    @property
    def missing(self) -> list[str]:
        """Settings needed to send and receive, by their .env names."""
        need = {"WHATSAPP_ACCESS_TOKEN": self.access_token, "WHATSAPP_PHONE_NUMBER_ID": self.phone_number_id,
                "WHATSAPP_APP_SECRET": self.app_secret, "WHATSAPP_VERIFY_TOKEN": self.verify_token}
        if self.demo_mode:
            need["WHATSAPP_DEMO_NUMBER"] = self.demo_number
        return [k for k, v in need.items() if not v]

    @property
    def can_send(self) -> bool:
        return self.enabled and not self.missing

    def public(self) -> dict:
        """What the website may see: no token, no secret, the number masked."""
        return {"enabled": self.enabled, "configured": not self.missing, "missing": self.missing,
                "demo_mode": self.demo_mode, "recipient": mask(self.demo_number) if self.demo_mode else f"{len(self.allowed_numbers)} allowed numbers",
                "api_version": self.api_version, "ai_enabled": self.ai_enabled, "scheduler_enabled": self.scheduler_enabled,
                "has_business_account_id": bool(self.business_account_id)}


def load() -> Settings:
    """Read the settings now, so a change to .env takes effect without a restart."""
    version = setting("WHATSAPP_API_VERSION").strip() or DEFAULT_API_VERSION
    if not re.fullmatch(r"v\d+\.\d+", version):
        version = DEFAULT_API_VERSION
    try:
        hour = min(23, max(0, int(setting("WHATSAPP_REPORT_HOUR") or 8)))
    except ValueError:
        hour = 8
    return Settings(
        access_token=setting("WHATSAPP_ACCESS_TOKEN"), phone_number_id=digits(setting("WHATSAPP_PHONE_NUMBER_ID")),
        business_account_id=digits(setting("WHATSAPP_BUSINESS_ACCOUNT_ID")), app_secret=setting("WHATSAPP_APP_SECRET"),
        verify_token=setting("WHATSAPP_VERIFY_TOKEN"), api_version=version,
        enabled=_flag("WHATSAPP_ENABLED", False), demo_mode=_flag("WHATSAPP_DEMO_MODE", True),
        demo_number=digits(setting("WHATSAPP_DEMO_NUMBER")),
        allowed_numbers=tuple(d for d in (digits(x) for x in setting("WHATSAPP_ALLOWED_NUMBERS").split(",")) if d),
        ai_enabled=_flag("WHATSAPP_AI_ENABLED", False), scheduler_enabled=_flag("WHATSAPP_SCHEDULER_ENABLED", False),
        timezone=setting("WHATSAPP_TIMEZONE") or "Asia/Kolkata", report_day=(setting("WHATSAPP_REPORT_DAY") or "monday").lower()[:3],
        report_hour=hour,
    )
