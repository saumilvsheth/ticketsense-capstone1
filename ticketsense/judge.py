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
from .llm import CacheMiss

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


# Added only when the first answer was cut off. On a borderline case the judge can argue with itself inside "issues"
# until it runs out of tokens, and Groq then rejects the unfinished JSON (400, json_validate_failed). A separate retry
# leaves the first request unchanged, so saved answers still match.
SHORT_ANSWER = """\

Your last answer was too long and was cut off. Answer again, briefly:
- at most 3 issues, each at most 15 words
- conclusions only: do not think out loud inside the JSON
- "within 7 days" includes day 7: a days_since_delivery of 7 is inside the window, 8 is outside"""
CUT_OFF = "json_validate_failed"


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


def short_judge_messages(ticket_text, observations, action, reply):
    system, user = judge_messages(ticket_text, observations, action, reply)
    return [system, {**user, "content": user["content"] + "\n" + SHORT_ANSWER}]


def error_code(err) -> str:
    """The provider's short code only. Its full message can quote the ticket, so it is not kept."""
    return str(getattr(err, "code", None) or "")


def run_judge(ticket_text, observations, action, reply, call, model=JUDGE) -> dict:
    """Returns {"verdict", "confidence", "issues", "reasoning", "escalate", "decided_by", tokens...}."""
    out = {"verdict": "fail", "confidence": "low", "issues": [], "reasoning": "", "escalate": True,
           "decided_by": "", "model": model, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0,
           "cost_usd": 0.0, "replayed": False,
           "retried": False, "error_code": ""}
    ticket = (ticket_text, observations, action, reply)
    try:
        try:
            reply_ = call(judge_messages(*ticket), model, max_tokens=400, call_id="judge")
        except Exception as err:
            # In replay mode a cut-off first answer was never saved, so look for the saved retry instead.
            if error_code(err) != CUT_OFF and not isinstance(err, CacheMiss):
                raise
            reply_ = call(short_judge_messages(*ticket), model, max_tokens=400, call_id="judge-retry")
            out["retried"] = True
    except Exception as err:
        code = error_code(err)
        out["error_code"] = code
        out["decided_by"] = f"fallback: {type(err).__name__}"
        out["issues"] = [f"judge unavailable ({code})" if code else "judge unavailable"]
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
