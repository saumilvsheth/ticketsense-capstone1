"""The judge's one retry after a cut-off answer, and what is recorded when it still fails."""
import json

import httpx
import pytest
from openai import BadRequestError

from ticketsense.judge import SHORT_ANSWER, run_judge
from ticketsense.llm import CacheMiss

TICKET = ("refund please", [{"order_id": "KRT-1", "days_since_delivery": 7}], "START_REFUND", "Your refund has been started.")


def bad_request(code):
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    return BadRequestError("rejected", response=response, body={"code": code, "failed_generation": "secret ticket text"})


class ScriptedJudge:
    """Plays back a list of answers; an exception in the list is raised."""

    def __init__(self, *script):
        self.script, self.prompts = list(script), []

    def __call__(self, messages, model, **_):
        self.prompts.append(messages[1]["content"])
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return {"content": json.dumps({"verdict": step, "confidence": "high", "issues": [], "reasoning": "x"}),
                "prompt_tokens": 10, "completion_tokens": 5, "latency_ms": 1.0, "cost_usd": 0.0, "cached": False}


@pytest.mark.parametrize("first", [bad_request("json_validate_failed"), CacheMiss("not saved")])
@pytest.mark.parametrize("verdict", ["pass", "fail"])
def test_cut_off_answer_is_retried_once_with_the_short_prompt(first, verdict):
    judge = ScriptedJudge(first, verdict)
    out = run_judge(*TICKET, call=judge)
    assert out["decided_by"] == "ai" and out["retried"] and out["verdict"] == verdict
    assert out["escalate"] is (verdict == "fail")
    assert SHORT_ANSWER not in judge.prompts[0] and judge.prompts[1].endswith(SHORT_ANSWER)


def test_second_cut_off_still_goes_to_a_person_and_records_the_code():
    judge = ScriptedJudge(bad_request("json_validate_failed"), bad_request("json_validate_failed"))
    out = run_judge(*TICKET, call=judge)
    assert len(judge.prompts) == 2 and out["verdict"] == "fail" and out["escalate"]
    assert out["error_code"] == "json_validate_failed" and "json_validate_failed" in out["issues"][0]
    assert "secret ticket text" not in json.dumps(out)


def test_other_errors_are_not_retried():
    judge = ScriptedJudge(bad_request("model_not_found"))
    out = run_judge(*TICKET, call=judge)
    assert len(judge.prompts) == 1 and out["escalate"] and out["error_code"] == "model_not_found"


def test_normal_answer_needs_one_call():
    judge = ScriptedJudge("pass")
    out = run_judge(*TICKET, call=judge)
    assert len(judge.prompts) == 1 and not out["retried"] and not out["escalate"]
