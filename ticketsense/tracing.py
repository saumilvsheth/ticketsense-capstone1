"""Send each ticket's decision record to Langfuse as one trace, if Langfuse keys are set.

Tracing must never break or slow down ticket handling, so every Langfuse call is wrapped and failures are ignored.
Only masked ticket text is sent. Our own database keeps the full record, so dashboards work without Langfuse.
"""
from __future__ import annotations

import logging

from .config import Settings

log = logging.getLogger("ticketsense.tracing")
_client = None
_tried = False


def client(settings: Settings):
    global _client, _tried
    if _tried:
        return _client
    _tried = True
    if not settings.langfuse_enabled:
        return None
    try:
        from langfuse import Langfuse
        _client = Langfuse(public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
                           host=settings.langfuse_host, environment="simulation")
    except Exception as err:                      # bad keys or no network: carry on without tracing
        log.warning("Langfuse disabled: %s", type(err).__name__)
        _client = None
    return _client


def _usage(call):
    return {"input": int(call.get("prompt_tokens") or 0), "output": int(call.get("completion_tokens") or 0)}


def export(rec: dict, settings: Settings) -> str | None:
    """One trace per ticket: classify, agent steps, verification, judge and routing. Returns the trace id."""
    lf = client(settings)
    if lf is None:
        return None
    try:
        from langfuse import propagate_attributes
        tags = [rec["source"], rec["status"], rec["intent"]] + (["money"] if rec["money"] else [])
        with propagate_attributes(trace_name="ticket", session_id=rec.get("run_id") or rec["source"],
                                  tags=tags, metadata={"ticket_id": rec["ticket_id"], "request_id": rec["request_id"]}):
            with lf.start_as_current_observation(name="ticket", as_type="chain",
                                                 input={"text": rec["text"], "guardrail_flags": rec["guardrails"]["flags"]},
                                                 output={"action": rec["action"], "status": rec["status"],
                                                         "reply_sent": rec["reply_sent"]}) as root:
                c = rec["classification"]
                with lf.start_as_current_observation(name="classify", as_type="generation", model=c["model"],
                                                     input={"prompt_version": c["prompt_version"]},
                                                     output={"intent": c["intent"], "confidence": c["confidence"]},
                                                     usage_details=_usage(c), cost_details={"total": c["cost_usd"]},
                                                     metadata={"replayed": c["replayed"], "latency_ms": c["latency_ms"]}):
                    pass
                agent = rec.get("agent")
                if agent:
                    with lf.start_as_current_observation(name="agent", as_type="agent",
                                                         output={"action": agent["action"], "reply": agent["reply"]}):
                        for i, call in enumerate(agent["calls"], 1):
                            with lf.start_as_current_observation(name=f"agent step {i}", as_type="generation",
                                                                 model=call["model"], usage_details=_usage(call),
                                                                 cost_details={"total": call.get("cost_usd") or 0.0},
                                                                 metadata={"replayed": call["replayed"],
                                                                           "latency_ms": call["latency_ms"]}):
                                pass
                        for step in agent["steps"]:
                            with lf.start_as_current_observation(name=step["action"], as_type="tool",
                                                                 input=step["arguments"], output=step["observation"]):
                                pass
                v = rec.get("verification")
                if v:
                    with lf.start_as_current_observation(name="verify", as_type="guardrail",
                                                         output={"passed": v["passed"], "problems": v["problems"]},
                                                         level="DEFAULT" if v["passed"] else "WARNING"):
                        pass
                j = rec.get("judge")
                if j:
                    with lf.start_as_current_observation(name="judge", as_type="evaluator", model=j["model"],
                                                         output={"verdict": j["verdict"], "issues": j["issues"]},
                                                         usage_details=_usage(j), cost_details={"total": j["cost_usd"]}):
                        pass
                trace_id = lf.get_current_trace_id()
                root.score_trace(name="verified", value=1.0 if (v or {}).get("passed", True) else 0.0, data_type="NUMERIC")
                root.score_trace(name="needs_human", value=1.0 if rec["status"].startswith("pending") else 0.0,
                                 data_type="NUMERIC")
                if j:
                    root.score_trace(name="judge_pass", value=1.0 if j["verdict"] == "pass" else 0.0, data_type="NUMERIC")
        return trace_id
    except Exception as err:
        log.warning("trace export failed: %s", type(err).__name__)
        return None


def score(trace_id, name, value, settings: Settings, comment=None):
    """Attach a later score to a trace, e.g. a reviewer's decision or a correct/incorrect evaluation result."""
    lf = client(settings)
    if lf is None or not trace_id:
        return
    try:
        lf.create_score(trace_id=trace_id, name=name, value=value, comment=comment)
    except Exception:
        pass


def flush(settings: Settings):
    lf = client(settings)
    if lf is not None:
        try:
            lf.flush()
        except Exception:
            pass
