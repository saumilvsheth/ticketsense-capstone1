"""The one door to the model: saved answers first, then (in live mode only) Groq, with pacing and retries.

Cache keys are computed exactly as in the course notebook, so every answer the notebook already paid for in free
quota is replayed here at no cost. Every call is recorded with tokens, cost, latency and whether it was replayed.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections import deque
from datetime import date
from pathlib import Path

from openai import (APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError)

from .config import GROQ_BASE_URL, PRICES, Settings

MAX_TOKENS = 800
HTTP_TIMEOUT_S = 30
MAX_TRIES = 3
RPM_BUDGET = 8            # Groq free plan: 10 requests a minute per model; keep a margin
RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)


class CacheMiss(RuntimeError):
    """Replay mode and no saved answer for this exact request."""


class LiveCapReached(RuntimeError):
    """The daily cap on live model calls is used up."""


class NoApiKey(RuntimeError):
    """Live mode needs GROQ_API_KEY."""


def cache_key(model, messages, json_mode, max_tokens):
    """Identical to the notebook's _cache_key, so its saved answers match."""
    blob = json.dumps({"model": model, "messages": messages, "json_mode": json_mode, "max_tokens": max_tokens,
                       "temperature": 0, "reasoning_effort": "low"}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


def cost_usd(model, prompt_tokens, completion_tokens):
    price = PRICES.get(model)
    if not price:
        return 0.0
    return (prompt_tokens * price["input"] + completion_tokens * price["output"]) / 1_000_000


def retry_after_of(err):
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def backoff_seconds(attempt, retry_after=None):
    if retry_after is not None:
        return min(retry_after, 60.0) + random.uniform(0, 1)
    return min(20, 2 ** attempt) + random.uniform(0, 1)


def _load(path: Path) -> dict:
    try:
        with open(path, encoding="utf8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


class LLM:
    """Callable with the notebook's signature: llm(messages, model, json_mode=True, max_tokens=800, call_id=None)."""

    def __init__(self, settings: Settings, mode: str | None = None, client=None):
        self.settings = settings
        self.mode = mode or settings.llm_mode
        self.cache_path = Path(settings.cache_dir) / "llm_cache.json"
        self.cache = _load(self.cache_path)
        self.replay = _load(settings.replay_cache)
        self._client = client
        self._lock = threading.Lock()
        self._window: dict[str, deque] = {}
        self.usage: list[dict] = []           # one row per call (replayed or live)
        self.used_keys: set[str] = set()      # every saved answer this process used (exported for replay)
        self._cap_path = Path(settings.cache_dir) / "live_calls.json"

    # --- helpers -------------------------------------------------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            if not self.settings.groq_api_key:
                raise NoApiKey("GROQ_API_KEY is not set")
            self._client = OpenAI(base_url=GROQ_BASE_URL, api_key=self.settings.groq_api_key, max_retries=0,
                                  timeout=HTTP_TIMEOUT_S)
        return self._client

    def has_answer(self, model, messages, json_mode=True, max_tokens=MAX_TOKENS) -> bool:
        key = cache_key(model, messages, json_mode, max_tokens)
        return key in self.cache or key in self.replay

    def live_calls_today(self) -> int:
        data = _load(self._cap_path)
        return data.get("count", 0) if data.get("day") == date.today().isoformat() else 0

    def _count_live_call(self):
        today = date.today().isoformat()
        count = self.live_calls_today() + 1
        os.makedirs(self._cap_path.parent, exist_ok=True)
        with open(self._cap_path, "w", encoding="utf8") as f:
            json.dump({"day": today, "count": count}, f)

    def _pace(self, model):
        window = self._window.setdefault(model, deque())
        while True:
            now = time.time()
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) < RPM_BUDGET:
                window.append(now)
                return
            time.sleep(window[0] + 60.05 - now)

    def _save_cache(self):
        os.makedirs(self.cache_path.parent, exist_ok=True)
        tmp = str(self.cache_path) + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            json.dump(self.cache, f, ensure_ascii=False)
        os.replace(tmp, self.cache_path)

    def _record(self, call_id, model, prompt_tokens, completion_tokens, latency_ms, replayed):
        row = {"call_id": call_id, "model": model, "prompt_tokens": prompt_tokens,
               "completion_tokens": completion_tokens, "latency_ms": latency_ms, "replayed": replayed,
               "cost_usd": cost_usd(model, prompt_tokens, completion_tokens)}
        self.usage.append(row)
        return row

    @staticmethod
    def _request(model, messages, json_mode, max_tokens):
        kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss"):
            kwargs["extra_body"] = {"reasoning_effort": "low"}
        elif model.startswith("qwen/"):
            kwargs["extra_body"] = {"reasoning_effort": "none"}   # Qwen: answer directly, no hidden thinking
        return kwargs

    # --- the call --------------------------------------------------------------------------------------------
    def __call__(self, messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, **_):
        key = cache_key(model, messages, json_mode, max_tokens)
        hit = self.cache.get(key) or self.replay.get(key)
        if hit is not None:
            self.used_keys.add(key)
            row = self._record(call_id, model, hit["prompt_tokens"], hit["completion_tokens"], hit["latency_ms"], True)
            return {**hit, "model": model, "cached": True, "tokens": hit["prompt_tokens"] + hit["completion_tokens"],
                    "cost_usd": row["cost_usd"]}
        if self.mode != "live":
            raise CacheMiss("no saved answer for this request (replay mode)")
        with self._lock:
            if self.live_calls_today() >= self.settings.live_daily_cap:
                raise LiveCapReached(f"daily cap of {self.settings.live_daily_cap} live calls reached")
        for attempt in range(1, MAX_TRIES + 1):
            self._pace(model)
            t0 = time.perf_counter()
            try:
                response = self.client.chat.completions.create(**self._request(model, messages, json_mode, max_tokens))
            except RETRYABLE as err:
                if attempt == MAX_TRIES or "per day" in str(err).lower():
                    raise
                time.sleep(backoff_seconds(attempt, retry_after_of(err)))
                continue
            with self._lock:
                self._count_live_call()
            content = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            if content:
                self.used_keys.add(key)
                with self._lock:
                    self.cache[key] = {"content": content, "prompt_tokens": prompt_tokens,
                                       "completion_tokens": completion_tokens, "latency_ms": latency_ms}
                    self._save_cache()
            row = self._record(call_id, model, prompt_tokens, completion_tokens, latency_ms, False)
            return {"content": content, "model": model, "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens, "tokens": prompt_tokens + completion_tokens,
                    "latency_ms": latency_ms, "cached": False, "cost_usd": row["cost_usd"]}
        raise RuntimeError("unreachable")


    def export_replay(self, path: Path):
        """Write every saved answer this process used to a file the deployed app replays from."""
        merged = _load(path)
        for key in self.used_keys:
            merged[key] = self.cache.get(key) or self.replay[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf8") as f:
            json.dump(merged, f, ensure_ascii=False)
        return len(merged)
