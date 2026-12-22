"""One ticket, end to end: guardrails -> classify -> agent (sandbox) -> verify -> judge -> route -> record.

Routing rules (plan, section 5):
- Anything that failed a check, was unsure, or is not an order-desk task the agent handles -> analyst.
- Anything that moves money (a refund, or a cancellation, which starts a refund) -> analyst recommends, manager
  approves. Only then is the change applied to the real order records.
- Everything else that passed every check is sent automatically; the analyst spot-checks a random 5%.
The customer always gets either a verified reply or the holding reply, never an unverified one.
"""
from __future__ import annotations

import random
import re
import time
import uuid

from . import tracing
from .agent import run_agent
from .classifier import AGENT_INTENTS, classify
from .config import AGENT_MODEL, CLASSIFIER_MODEL, WINNER_PROMPT, Settings
from .guardrails import check_input
from .judge import run_judge
from .kartly import HOLDING_REPLY, POLICY
from .verify import MONEY_ACTIONS, citations, status_claims, verify

AUTO_ACTIONS = {"SHARE_STATUS", "OFFER_RETURN", "ASK_ORDER_ID"}
RISKY_ACTIONS = {"CANCEL_ORDER", "START_REFUND", "OFFER_RETURN"}


def _judge_reason(mode, action, money, label, flags, reply):
    if mode == "off":
        return None
    if mode == "all":
        return "evaluation mode: every agent reply is judged"
    reasons = []
    if action in RISKY_ACTIONS:
        reasons.append(f"action {action}")
    if money:
        reasons.append("money involved")
    if label["confidence"] == "low":
        reasons.append("classifier unsure")
    if flags:
        reasons.append("guardrail flag")
    if re.search(r"₹|\bRs\.?|\bINR", reply):
        reasons.append("reply quotes an amount")
    return ", ".join(reasons) or None


def process_ticket(text, llm, store, settings: Settings, ticket_id=None, source="live", run_id=None,
                   judge_mode=None, rng=None, gold=None) -> dict:
    t0 = time.perf_counter()
    rng = rng or random.Random()
    judge_mode = judge_mode or settings.judge_mode
    request_id = uuid.uuid4().hex[:8]
    ticket_id = ticket_id or f"T-{request_id}"
    guard = check_input(text)
    reasons, explanation = [], []

    # 1. Classify
    label = classify(guard.text, WINNER_PROMPT, CLASSIFIER_MODEL, call=llm, call_id="classify")
    explanation.append(f"Intent: {label['intent']} ({label['confidence']} confidence, {label['decided_by']}).")
    if guard.flags:
        reasons.append("guardrail: " + ", ".join(guard.flags))
        explanation.append("Input guardrails flagged: " + ", ".join(guard.flags) + ".")

    agent = verification = judge = None
    action, proposed_reply = "ESCALATE", HOLDING_REPLY
    order_id = guard.order_ids[0] if len(guard.order_ids) == 1 else None
    money = label["intent"] == "get_refund"

    if not label["valid"]:
        reasons.append(f"classifier failed ({label['decided_by']})")
    elif label["intent"] not in AGENT_INTENTS:
        reasons.append(f"intent {label['intent']} is handled by a person")
    elif label["needs_human"]:
        reasons.append("classifier unsure")
    else:
        # 2. Agent on a sandbox copy of the orders: lookups are real, changes are only proposals
        result, _sandbox = run_agent(guard.text, AGENT_MODEL, store.orders(), call=llm)
        action, proposed_reply = result.action, result.reply
        money = money or action in MONEY_ACTIONS
        agent = result.model_dump()
        explanation.append(f"Agent proposed {action} after {len(result.steps)} tool call(s): "
                           + (", ".join(s["action"] for s in result.steps) or "none") + ".")
        if result.decided_by != "ai":
            reasons.append(f"agent {result.decided_by}")
        if action == "ESCALATE":
            reasons.append("agent escalated")

        # 3. Verify (code)
        verification = verify(result, label["intent"], guard.order_ids)
        if verification["passed"]:
            explanation.append(f"All code checks passed; {len(verification['citations'])} fact(s) cited to tool results.")
        else:
            reasons.append("verification failed: " + verification["problems"][0])
            explanation.append("Code checks failed: " + "; ".join(verification["problems"]) + ".")
        if verification.get("policy_clause"):
            explanation.append(f'Policy applied ({verification["policy_clause"]}): {POLICY[verification["policy_clause"]]}')

        # 4. Judge (model), only when risky in live use; it can escalate but never approve a failed check
        why = _judge_reason(judge_mode, action, money, label, guard.flags, proposed_reply)
        if why and action != "ASK_ORDER_ID":
            judge = run_judge(guard.text, result.observations, action, proposed_reply, call=llm)
            judge["why_run"] = why
            explanation.append(f"Judge ({why}): {judge['verdict']}, {judge['confidence']} confidence"
                               + (f" - {'; '.join(judge['issues'])}" if judge["issues"] else "") + ".")
            if judge["escalate"]:
                reasons.append(f"judge: {judge['verdict']} ({judge['confidence']})")

    # 5. Route
    if reasons:
        status, role = "pending_analyst", "analyst"
    elif money:
        status, role = "pending_analyst", "analyst"
        reasons.append("money involved: analyst recommends, manager approves")
    elif action in AUTO_ACTIONS:
        status, role = "sent", None
    else:
        status, role = "pending_analyst", "analyst"
        reasons.append(f"action {action} needs a person")
    auto = status == "sent"
    reply_sent = proposed_reply if auto else HOLDING_REPLY
    sample = auto and rng.random() < settings.sample_rate
    explanation.append("Sent automatically." if auto else "Held for review: " + "; ".join(reasons) + ".")
    if sample:
        explanation.append("Picked for the 5% random quality check.")

    # 6. Totals and record
    calls = [label] + (agent["calls"] if agent else []) + ([judge] if judge else [])
    totals = {"llm_calls": sum(1 for c in calls if c.get("prompt_tokens")),
              "replayed_calls": sum(1 for c in calls if c.get("replayed")),
              "tokens": sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in calls),
              "cost_usd": round(sum(c.get("cost_usd") or 0.0 for c in calls), 8),
              "model_latency_ms": round(sum(c.get("latency_ms") or 0.0 for c in calls), 1),
              "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
    if totals["replayed_calls"]:
        totals["latency_ms"] = totals["model_latency_ms"]   # replayed answers report the original model latency

    rec = {"ticket_id": ticket_id, "request_id": request_id, "source": source, "run_id": run_id,
           "text": guard.text, "order_id": order_id,
           "guardrails": {"flags": guard.flags, "pii_found": guard.pii_found, "order_ids": guard.order_ids},
           "classification": label, "intent": label["intent"], "agent": agent, "verification": verification,
           "judge": judge, "action": action, "proposed_reply": proposed_reply, "reply_sent": reply_sent,
           "status": status, "required_role": role, "money": money, "sample_check": sample,
           "routing_reasons": reasons, "explanation": explanation, "totals": totals, "gold": gold}
    rec["trace_id"] = tracing.export(rec, settings)
    store.save_ticket(rec)
    return rec


def verify_reviewer_reply(reply, rec, store):
    """A reviewer's edited reply is checked too: every fact must match the current order record."""
    steps = list((rec.get("agent") or {}).get("steps") or [])
    orders = store.orders()
    for oid in rec["guardrails"]["order_ids"]:
        if oid in orders:
            from .agent import Tools
            steps.append({"action": "get_order", "arguments": {"order_id": oid}, "observation": Tools(orders).get_order(oid)})
    for topic, text in POLICY.items():
        steps.append({"action": "get_policy", "arguments": {"topic": topic}, "observation": {"topic": topic, "policy": text}})
    problems = [f"{c['fact']} is not in the records" for c in citations(reply, steps) if c["source"] is None]
    problems += status_claims(reply, steps)
    return problems


def review(store, settings: Settings, ticket_id, role, reviewer, decision, reply=None, note=None) -> str:
    """Apply a reviewer's decision. Returns a short message for the UI. Raises ValueError on a bad request."""
    t = store.ticket(ticket_id)
    if t is None:
        raise ValueError("unknown ticket")
    rec = t["record"]

    if decision in ("sample_correct", "sample_incorrect"):
        if role != "analyst" or not t["sample_check"]:
            raise ValueError("only analysts mark sampled replies")
        store.add_review(ticket_id, role, reviewer, decision, note=note, sample_result=decision.removeprefix("sample_"))
        tracing.score(rec.get("trace_id"), "sample_check", 1.0 if decision == "sample_correct" else 0.0, settings, note)
        return "sample check recorded"

    if t["status"] != f"pending_{role}":
        raise ValueError(f"this ticket is not waiting for the {role}")
    final = (reply or "").strip() or rec["proposed_reply"]
    if decision in ("approve", "edit", "recommend_approve") and final != HOLDING_REPLY:
        problems = verify_reviewer_reply(final, rec, store)
        if problems:
            raise ValueError("reply failed verification: " + "; ".join(problems))

    if role == "analyst" and t["money"]:
        if decision not in ("recommend_approve", "recommend_reject"):
            raise ValueError("money tickets need a recommendation; the manager decides")
        store.add_review(ticket_id, role, reviewer, decision, final_reply=final, note=note, new_status="pending_manager")
        tracing.score(rec.get("trace_id"), "analyst_recommendation", 1.0 if decision == "recommend_approve" else 0.0, settings, note)
        return "sent to the manager"

    if decision in ("approve", "edit"):
        outcome = store.apply_action(ticket_id) if t["action"] in MONEY_ACTIONS and decision == "approve" else ""
        if outcome.startswith("not done"):
            store.add_review(ticket_id, role, reviewer, "blocked", note=outcome, new_status=f"pending_{role}")
            raise ValueError(outcome)
        store.add_review(ticket_id, role, reviewer, decision, final_reply=final, note=note, new_status="closed",
                         reply_sent=final)
        tracing.score(rec.get("trace_id"), f"{role}_decision", 1.0, settings, decision)
        return "approved and sent" + (" (order updated)" if outcome == "done" else "")
    if decision == "reject":
        final = (reply or "").strip() or HOLDING_REPLY
        store.add_review(ticket_id, role, reviewer, "reject", final_reply=final, note=note, new_status="closed",
                         reply_sent=final)
        tracing.score(rec.get("trace_id"), f"{role}_decision", 0.0, settings, note)
        return "rejected; no change made to the order"
    raise ValueError(f"unknown decision {decision}")
