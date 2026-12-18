"""Who may be messaged and who may give commands. The browser never chooses a phone number.

Demo mode (the default): every message goes to WHATSAPP_DEMO_NUMBER and only that number's replies are acted on.
Outside demo mode: only numbers listed in WHATSAPP_ALLOWED_NUMBERS, never an arbitrary one.
"""
from __future__ import annotations

from whatsapp_agent.config import Settings, digits


class RecipientRefused(Exception):
    pass


def recipient(cfg: Settings, requested: str | None = None) -> str:
    """The number to send to. A requested number is only accepted if it is the allowed one."""
    if cfg.demo_mode:
        if not cfg.demo_number:
            raise RecipientRefused("Demo mode is on but WHATSAPP_DEMO_NUMBER is not set.")
        if requested and digits(requested) != cfg.demo_number:
            raise RecipientRefused("In demo mode messages only go to the demo number.")
        return cfg.demo_number
    allowed = set(cfg.allowed_numbers)
    number = digits(requested or "")
    if not number and len(allowed) == 1:
        return next(iter(allowed))
    if number not in allowed:
        raise RecipientRefused("This number is not in WHATSAPP_ALLOWED_NUMBERS.")
    return number


def may_command(cfg: Settings, sender: str) -> bool:
    """Whether an incoming message may change anything."""
    s = digits(sender)
    if not s:
        return False
    if cfg.demo_mode:
        return s == cfg.demo_number
    return s in set(cfg.allowed_numbers)
