"""Access rules for the public link: reviewer logins and limits on how much a visitor can submit.

Kept apart from the Streamlit code so the rules can be tested directly.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass

from .config import MIN_PASSWORD_LENGTH, Settings, strong_enough

SESSION_LOGIN_FAILURES = 5        # wrong passwords allowed per browser session before it is blocked


@dataclass
class Decision:
    ok: bool
    message: str = ""


def check_login(store, settings: Settings, role: str, password: str, session_failures: int) -> Decision:
    """Accept a reviewer login, or say why not. Wrong passwords are counted per session and across all visitors."""
    expected = settings.analyst_password if role == "analyst" else settings.manager_password
    if not expected:
        return Decision(False, f"{role.title()} logins are off: set {role.upper()}_PASSWORD.")
    if not strong_enough(expected):
        return Decision(False, f"{role.title()} logins are off: {role.upper()}_PASSWORD must be at least "
                               f"{MIN_PASSWORD_LENGTH} characters.")
    if session_failures >= SESSION_LOGIN_FAILURES:
        return Decision(False, "Too many wrong passwords in this session. Close the tab and try again later.")
    if store.failed_logins_since(role, settings.login_lock_minutes) >= settings.login_max_failures:
        return Decision(False, f"{role.title()} logins are paused for up to {settings.login_lock_minutes} minutes "
                               "after repeated wrong passwords.")
    if password and hmac.compare_digest(password.encode(), expected.encode()):
        return Decision(True)
    store.record_failed_login(role)
    return Decision(False, "Wrong password.")


def chat_allowed(store, settings: Settings, session_count: int) -> Decision:
    """Limit chat messages per visitor session and for all visitors together, so the queue cannot be flooded."""
    if session_count >= settings.chat_session_cap:
        return Decision(False, f"This demo allows {settings.chat_session_cap} messages per visit.")
    if store.chat_tickets_since(60) >= settings.chat_hourly_cap:
        return Decision(False, "The demo is busy: the hourly message limit is reached. Please try again later.")
    return Decision(True)
