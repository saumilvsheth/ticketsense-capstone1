"""Settings, read once from the environment (and a local .env file). Secrets are never printed or logged."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMALL = "openai/gpt-oss-20b"
LARGE = "openai/gpt-oss-120b"
JUDGE = "qwen/qwen3.8-27b"

# Groq on-demand list prices, USD per 1M tokens (console.groq.com/docs/models, checked 2026-12-22).
# The free plan costs $0; these show what Kartly would pay at scale.
PRICES = {
    SMALL: {"input": 0.17, "output": 0.36},
    LARGE: {"input": 0.33, "output": 0.71},
    JUDGE: {"input": 0.80, "output": 4.00},
}

WINNER_PROMPT = "v1-zero"     # chosen on DEV in the notebook (Task 5)
CLASSIFIER_MODEL = LARGE      # chosen on TEST in the notebook (Task 10)
AGENT_MODEL = LARGE


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    groq_api_key: str | None = field(default_factory=lambda: os.environ.get("GROQ_API_KEY") or None)
    # replay: answers come only from saved model answers (no API calls). live: saved answers first, then Groq.
    llm_mode: str = field(default_factory=lambda: os.environ.get("TS_LLM_MODE", "replay"))
    live_daily_cap: int = field(default_factory=lambda: int(os.environ.get("TS_LIVE_DAILY_CAP", "40")))
    cache_dir: Path = field(default_factory=lambda: Path(os.environ.get("TS_CACHE_DIR", ROOT / ".cache")))
    replay_cache: Path = field(default_factory=lambda: ROOT / "data" / "replay_cache.json")
    database_url: str = field(default_factory=lambda: os.environ.get(
        "DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'ticketsense.db'}"))
    judge_mode: str = field(default_factory=lambda: os.environ.get("TS_JUDGE_MODE", "risky"))   # all | risky | off
    sample_rate: float = field(default_factory=lambda: float(os.environ.get("TS_SAMPLE_RATE", "0.05")))
    analyst_password: str | None = field(default_factory=lambda: os.environ.get("ANALYST_PASSWORD") or None)
    manager_password: str | None = field(default_factory=lambda: os.environ.get("MANAGER_PASSWORD") or None)
    langfuse_public_key: str | None = field(default_factory=lambda: os.environ.get("LANGFUSE_PUBLIC_KEY") or None)
    langfuse_secret_key: str | None = field(default_factory=lambda: os.environ.get("LANGFUSE_SECRET_KEY") or None)
    langfuse_host: str | None = field(default_factory=lambda: os.environ.get("LANGFUSE_HOST") or None)
    tracing: bool = field(default_factory=lambda: _bool("TS_TRACING", True))
    # --- abuse limits for the public link ---
    api_key: str | None = field(default_factory=lambda: os.environ.get("TS_API_KEY") or None)   # unset = API ticket endpoints off
    api_rate_per_minute: int = field(default_factory=lambda: int(os.environ.get("TS_API_RATE_PER_MINUTE", "30")))
    chat_session_cap: int = field(default_factory=lambda: int(os.environ.get("TS_CHAT_SESSION_CAP", "10")))
    chat_hourly_cap: int = field(default_factory=lambda: int(os.environ.get("TS_CHAT_HOURLY_CAP", "60")))
    login_max_failures: int = field(default_factory=lambda: int(os.environ.get("TS_LOGIN_MAX_FAILURES", "10")))
    login_lock_minutes: int = field(default_factory=lambda: int(os.environ.get("TS_LOGIN_LOCK_MINUTES", "15")))

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.tracing and self.langfuse_public_key and self.langfuse_secret_key)


def get_settings() -> Settings:
    return Settings()


MIN_PASSWORD_LENGTH = 12


def strong_enough(password: str | None) -> bool:
    """Reviewer passwords must be long; short ones are refused rather than accepted."""
    return bool(password) and len(password) >= MIN_PASSWORD_LENGTH
