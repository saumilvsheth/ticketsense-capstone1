"""Test fixtures: a throwaway database and stand-in models (no API calls, no cost, same result every time)."""
import json

import pytest

from ticketsense.agent import AGENT_RULES
from ticketsense.config import Settings
from ticketsense.judge import JUDGE_RULES
from ticketsense.kartly import ORDERS
from ticketsense.store import Store


@pytest.fixture
def settings(tmp_path):
    return Settings(groq_api_key=None, llm_mode="replay", cache_dir=tmp_path / "cache",
                    replay_cache=tmp_path / "none.json", database_url=f"sqlite:///{tmp_path / 'db.sqlite'}",
                    judge_mode="risky", sample_rate=0.0, analyst_password="analyst-test-pass", manager_password="manager-test-pass",
                    api_key="api-test-key",
                    langfuse_public_key=None, langfuse_secret_key=None, tracing=False)


@pytest.fixture
def store(settings):
    return Store(settings.database_url)


def order_in(status, refund=None, recent=None):
    from ticketsense.kartly import days_since
    for oid, o in ORDERS.items():
        if o["status"] != status:
            continue
        if refund is not None and (o["refund"] is None) == refund:
            continue
        if recent is not None and o["delivery_date"] and (days_since(o["delivery_date"]) <= 7) != recent:
            continue
        if refund is None and o["refund"] is not None:
            continue
        return oid
    raise LookupError(status)


class FakeLLM:
    """Answers by prompt type: a fixed label, a scripted list of agent steps, and a judge verdict."""

    def __init__(self, intent="track_order", confidence="high", agent_steps=(), verdict="pass", fail=False):
        self.intent, self.confidence, self.verdict, self.fail = intent, confidence, verdict, fail
        self.agent_steps = list(agent_steps)
        self.calls = []
        self.mode = "fake"

    def __call__(self, messages, model, json_mode=True, max_tokens=800, call_id=None, **_):
        self.calls.append(call_id)
        if self.fail:
            raise ConnectionError("model down")
        system = messages[0]["content"]
        if system == AGENT_RULES:
            content = json.dumps(self.agent_steps.pop(0)) if self.agent_steps else "not json"
        elif system == JUDGE_RULES:
            content = json.dumps({"verdict": self.verdict, "confidence": "high",
                                  "issues": [] if self.verdict == "pass" else ["misleading"], "reasoning": "x"})
        else:
            content = json.dumps({"intent": self.intent, "confidence": self.confidence, "summary": "s"})
        return {"content": content, "prompt_tokens": 10, "completion_tokens": 5, "tokens": 15, "latency_ms": 1.0,
                "cost_usd": 0.00001, "cached": False, "model": model}
