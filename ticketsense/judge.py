"""Layer 4: an LLM judge for what code cannot check (misleading wording, an unanswered question, tone).

It uses a different model family from the agent (Qwen vs GPT-OSS) so the two are less likely to share blind spots.
The judge can only escalate: a "fail", a low-confidence answer or an invalid answer sends the ticket to a person.
It can never overrule a failed code check.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import JUDGE
from .kartly import POLICY_TEXT, TODAY

JUDGE_RULES = f"""\
# Role
You review a reply that Kartly's order-desk assistant wants to send to a customer. Today is {TODAY}.
You are strict: if the reply could mislead the customer in any way, it fails.

# What you get
The customer's message, the order records the assistant looked up (the only facts it may use), Kartly's policy,
the action it chose and the reply it wrote.

# Check
1. Answers what the customer actually asked.
2. Every statement is supported by the records or the policy. Nothing is implied that the records do not show
   (for example "credited" when a refund is only processing, or a delivery date that is only an estimate).
3. Makes no promise of timing or outcome that the records or policy do not state.
4. The action fits the policy and what the customer asked.
5. Polite, clear and at most 60 words.

# Output
JSON only, with exactly these keys:
- "verdict": "pass" or "fail"
- "confidence": "high", or "low" when you are unsure
- "issues": a list of short strings, empty when the verdict is pass
- "reasoning": one short sentence

# Policy
{POLICY_TEXT}"""


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "fail"]
    confidence: Literal["high", "low"]
    issues: list[str] = Field(default_factory=list, max_length=8)
    reasoning: str = Field(default="", max_length=400)


def judge_messages(ticket_text, observations, action, reply):
    payload = {"customer_message": ticket_text, "records": observations, "action": action, "reply": reply}
    return [{"role": "system", "content": JUDGE_RULES},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)}]


def run_judge(ticket_text, observations, action, reply, call, model=JUDGE) -> dict:
    """Returns {"verdict", "confidence", "issues", "reasoning", "escalate", "decided_by", tokens...}."""
    out = {"verdict": "fail", "confidence": "low", "issues": [], "reasoning": "", "escalate": True,
           "decided_by": "", "model": model, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0,
           "cost_usd": 0.0, "replayed": False}
    try:
        reply_ = call(judge_messages(ticket_text, observations, action, reply), model, max_tokens=400, call_id="judge")
    except Exception as err:
        out["decided_by"] = f"fallback: {type(err).__name__}"
        out["issues"] = ["judge unavailable"]
        return out
    for key in ("prompt_tokens", "completion_tokens", "latency_ms", "cost_usd"):
        out[key] = reply_.get(key, 0)
    out["replayed"] = bool(reply_.get("cached"))
    try:
        verdict = Verdict.model_validate(json.loads(reply_.get("content", "")))
    except (json.JSONDecodeError, ValidationError, TypeError):
        out["decided_by"] = "fallback: invalid judge answer"
        out["issues"] = ["judge answer was not valid"]
        return out
    out.update(verdict.model_dump(), decided_by="ai",
               escalate=verdict.verdict == "fail" or verdict.confidence == "low")
    return out
