"""Deterministic verification, layers 1-3 of the plan (the LLM judge is layer 4, in judge.py).

Every check returns a named result with a pass/fail and a reason, and every fact in a reply gets a citation to the
tool and field it came from. These checks are code, so the model cannot talk its way past them.
"""
from __future__ import annotations

import json
import re

from .kartly import AMOUNT_RE, POLICY, POLICY_TEXT
from .guardrails import check_reply

FACT_PATTERNS = (("order id", r"KRT-\d{6}"), ("date", r"\d{4}-\d{2}-\d{2}"), ("tracking id", r"TRK\d{9}"))
MONEY_ACTIONS = {"START_REFUND", "CANCEL_ORDER"}      # a cancellation starts a refund, so it moves money too
# Status words a reply may only use when the records say so ("has been credited" while the refund is processing).
STATUS_CLAIM_RE = re.compile(r"\b(?:has|have|had|was|were|is|been|got)\s+(?:already\s+|now\s+|successfully\s+)?"
                             r"(credited|delivered|shipped|cancelled|canceled|refunded)\b", re.IGNORECASE)


def check(layer, name, passed, detail=""):
    return {"layer": layer, "name": name, "passed": bool(passed), "detail": detail}


def _find_source(value, steps):
    """The first tool call and field whose output contains this value."""
    for i, step in enumerate(steps, 1):
        obs = step["observation"]
        stack = [("", obs)]
        while stack:
            path, node = stack.pop()
            if isinstance(node, dict):
                stack += [(f"{path}.{k}" if path else k, v) for k, v in node.items()]
            elif str(node) == value or (isinstance(node, str) and value in node and path.endswith("policy")):
                return {"step": i, "tool": step["action"], "field": path}
    return None


def citations(reply, steps):
    """One entry per fact in the reply: what it is, and where it came from (or that it came from nowhere)."""
    cites = []
    for kind, pattern in FACT_PATTERNS:
        for value in dict.fromkeys(re.findall(pattern, reply)):
            cites.append({"fact": value, "type": kind, "source": _find_source(value, steps)})
    for raw in dict.fromkeys(re.findall(AMOUNT_RE, reply)):
        value = raw.replace(",", "")
        source = _find_source(value, steps)
        if source and not re.search(r"amount|refund", source["field"]):
            source = None                                   # digits that happen to match, not a real amount
        if source is None and value in {a.replace(",", "") for a in re.findall(AMOUNT_RE, POLICY_TEXT)}:
            source = {"step": None, "tool": "policy", "field": "refund"}
        cites.append({"fact": f"₹{value}", "type": "amount", "source": source})
    return cites


def status_claims(reply, steps):
    """Problems with status words that the records do not support."""
    orders = [s["observation"] for s in steps if s["action"] in ("get_order", "track_shipment") and "error" not in s["observation"]]
    refunds = [s["observation"].get("refund") for s in steps if s["action"] in ("get_order", "get_refund_status")]
    cancelled_now = any(s["action"] == "cancel_order" and s["observation"].get("ok") for s in steps)
    statuses = {o.get("status") for o in orders}
    refund_states = {r.get("status") for r in refunds if isinstance(r, dict)}
    problems = []
    for m in STATUS_CLAIM_RE.finditer(reply):
        before = reply[max(0, m.start() - 25):m.start()].lower()
        if re.search(r"\b(not|n't|never|yet to|once)\b", before + m.group(0).lower()):
            continue                                        # "has not been delivered", "once it is shipped"
        word = m.group(1).lower().replace("canceled", "cancelled")
        ok = {"credited": "credited" in refund_states,
              "refunded": "credited" in refund_states,
              "delivered": "delivered" in statuses,
              "shipped": bool(statuses & {"shipped", "delivered"}),
              "cancelled": "cancelled" in statuses or cancelled_now}[word]
        if not ok:
            problems.append(f'reply says "{m.group(0)}" but the records do not show it')
    return problems


def verify(result, intent=None, ticket_order_ids=None) -> dict:
    """Run layers 1-3 on an AgentResult. Returns {"passed", "checks", "citations", "problems"}."""
    reply, action, steps = result.reply, result.action, result.steps
    seen = json.dumps(result.observations, ensure_ascii=False)
    checks = []

    # Layer 1: grounding. Every fact must come from a tool, and belong to this customer's order.
    cites = citations(reply, steps)
    missing = [c["fact"] for c in cites if c["source"] is None]
    checks.append(check("grounding", "facts come from tool results", not missing,
                        f"not found in any tool result: {', '.join(missing)}" if missing else f"{len(cites)} facts cited"))
    if ticket_order_ids is not None:
        foreign = [x for x in re.findall(r"KRT-\d{6}", reply) if x not in ticket_order_ids]
        checks.append(check("grounding", "only the customer's own order", not foreign,
                            f"mentions an order the customer did not give: {', '.join(foreign)}" if foreign else ""))
    placeholders = re.findall(r"\[[^\]]+\]|\{[^}]+\}", reply)
    checks.append(check("grounding", "no placeholders", not placeholders, ", ".join(placeholders)))
    wrong_status = status_claims(reply, steps)
    checks.append(check("grounding", "status words match the records", not wrong_status, "; ".join(wrong_status)))

    # Layer 2: action. The action must match what really happened in this run.
    looked_up = [s["observation"] for s in steps if s["action"] == "get_order" and "error" not in s["observation"]]
    cancelled = any(s["action"] == "cancel_order" and s["observation"].get("ok") is True for s in steps)
    problems2 = []
    if cancelled and action != "CANCEL_ORDER":
        problems2.append(f"order was cancelled but the final action is {action}")
    if action == "CANCEL_ORDER" and not cancelled:
        problems2.append("CANCEL_ORDER without a successful cancel_order")
    if action in ("SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND") and not looked_up:
        problems2.append(f"{action} without a successful get_order")
    if intent is not None and action == "CANCEL_ORDER" and intent != "cancel_order":
        problems2.append(f"CANCEL_ORDER but the customer asked for {intent}")
    if intent is not None and action == "START_REFUND" and intent != "get_refund":
        problems2.append(f"START_REFUND but the customer asked for {intent}")
    checks.append(check("action", "claimed action really happened", not problems2, "; ".join(problems2)))

    # Layer 3: policy. Rules in code, each citing the policy clause it enforces.
    order = looked_up[0] if looked_up else None
    days = order.get("days_since_delivery") if order else None
    recent = days is not None and days <= 7                  # careful: 0 days is recent, not missing
    policy_problem, clause = None, None
    if action == "START_REFUND":
        clause = "refund"
        if not (order and order["status"] == "delivered" and order["refund"] is None and order["amount_inr"] <= 5000
                and recent):
            policy_problem = "refund not allowed: needs delivered, within 7 days, ₹5000 or less, no existing refund"
    elif action == "CANCEL_ORDER":
        clause = "cancel"
        if not (order and order["status"] in ("placed", "packed")):
            policy_problem = "only placed or packed orders can be cancelled"
    elif action == "OFFER_RETURN":
        clause = "return"
        if not (order and (order["status"] == "shipped" or (order["status"] == "delivered" and recent))):
            policy_problem = "returns are only for shipped orders or within 7 days of delivery"
    checks.append(check("policy", "action allowed by policy", policy_problem is None,
                        policy_problem or (f'policy "{clause}": {POLICY[clause]}' if clause else "no policy action")))

    # Reply form (length, links, personal data)
    form = check_reply(reply)
    checks.append(check("form", "reply format", not form, "; ".join(form)))

    problems = [f"{c['name']}: {c['detail']}" for c in checks if not c["passed"]]
    return {"passed": not problems, "checks": checks, "citations": cites, "problems": problems,
            "policy_clause": clause}
