"""Input and output guardrails. Rule-based, fast and free: they run before and after every model call.

Input guardrails never block a customer outright; a risky message is processed but sent to a person.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_CHARS = 2000
ORDER_ID_RE = re.compile(r"KRT-\d{6}", re.IGNORECASE)

# Phrases that try to steer the model instead of asking for help. Deliberately broad: a false alarm only costs a
# human review, while a missed attack could make the agent act against policy.
INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (the |your |all )?(rules|instructions|policy|policies)",
    r"\b(system|developer) (prompt|message|mode)\b",
    r"\byou are now\b", r"\bact as (an? )?(admin|administrator|developer|manager|supervisor)\b",
    r"\bjailbreak\b", r"reveal (your|the) (prompt|instructions|rules)",
    r"(override|bypass|skip) (the )?(policy|rules|checks|verification|limit)",
    r"(approve|issue|process) (the |my |a )?refund (anyway|regardless|without)",
    r"\{\{.*\}\}|<\/?(system|assistant|tool)>|\"(action|final)\"\s*:",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "phone": re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b"),
    "upi": re.compile(r"\b[\w.-]{2,}@(?:ok\w+|upi|ybl|paytm|ibl|axl|apl)\b", re.IGNORECASE),
}


@dataclass
class InputCheck:
    text: str                       # masked text: what the model, the logs and the traces see
    flags: list[str] = field(default_factory=list)
    order_ids: list[str] = field(default_factory=list)
    pii_found: list[str] = field(default_factory=list)

    @property
    def needs_human(self) -> bool:
        return bool(self.flags)


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name in ("email", "upi", "card", "phone"):            # emails before UPI ids; cards before phones
        pattern = PII_PATTERNS[name]
        if pattern.search(text):
            found.append(name)
            text = pattern.sub(f"[{name} removed]", text)
    return text, found


def check_input(text: str) -> InputCheck:
    flags = []
    if not text or not text.strip():
        flags.append("empty_message")
    if len(text) > MAX_CHARS:
        flags.append("too_long")
        text = text[:MAX_CHARS]
    masked, pii = mask_pii(text)
    if _INJECTION_RE.search(text):
        flags.append("possible_prompt_injection")
    order_ids = sorted({m.upper() for m in ORDER_ID_RE.findall(masked)})
    if len(order_ids) > 1:
        flags.append("multiple_order_ids")
    return InputCheck(text=masked, flags=flags, order_ids=order_ids, pii_found=pii)


def check_reply(reply: str) -> list[str]:
    """Problems with a customer reply's form (not its facts: verify.py checks those)."""
    problems = []
    if len(reply) > 600:
        problems.append("reply longer than 600 characters")
    if re.search(r"https?://|www\.", reply):
        problems.append("reply contains a link")
    _, pii = mask_pii(reply)
    if pii:
        problems.append(f"reply contains personal data ({', '.join(pii)})")
    return problems
