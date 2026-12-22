"""The resolution agent: a JSON ReAct loop over plain Python tools.

Production difference from the notebook: the tools run against a *sandbox* copy of the order records. A
cancellation the agent makes is only a proposal; it is applied to the real records after verification and any
required human approval (see pipeline.py). The prompt, tool outputs and message format are the notebook's, so
saved answers replay exactly.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Literal

from openai import BadRequestError
from pydantic import BaseModel

from .kartly import ACTIONS, ASK_ID_REPLY, HOLDING_REPLY, POLICY, TODAY, canonical, days_since

NOT_FOUND = "order not found"


class Tools:
    """The six tools, bound to one sandbox of orders (a dict of order_id -> order)."""

    def __init__(self, orders: dict):
        self.db = {oid: canonical(copy.deepcopy(o)) for oid, o in orders.items()}

    def get_order(self, order_id):
        order = self.db.get(order_id)
        if order is None:
            return {"error": NOT_FOUND}
        delivered_on = order["delivery_date"]
        return {**copy.deepcopy(order), "order_id": order_id,
                "days_since_delivery": days_since(delivered_on) if delivered_on else None}

    def track_shipment(self, order_id):
        order = self.db.get(order_id)
        if order is None:
            return {"error": NOT_FOUND}
        fields = ("status", "courier", "tracking_id", "ship_date", "eta", "delivery_date")
        return {"order_id": order_id, **{f: order[f] for f in fields}}

    def get_refund_status(self, order_id):
        order = self.db.get(order_id)
        if order is None:
            return {"error": NOT_FOUND}
        return {"order_id": order_id, "refund": copy.deepcopy(order["refund"])}

    def get_policy(self, topic):
        if topic not in POLICY:
            return {"error": f"unknown topic; valid topics: {', '.join(POLICY)}"}
        return {"topic": topic, "policy": POLICY[topic]}

    def cancel_order(self, order_id):
        order = self.db.get(order_id)
        if order is None:
            return {"ok": False, "error": NOT_FOUND}
        if order["status"] not in ("placed", "packed"):          # policy in code, not only in the prompt
            return {"ok": False, "error": f"cannot cancel an order that is {order['status']}"}
        order["status"] = "cancelled"
        order["refund"] = {"status": "processing", "amount_inr": order["amount_inr"], "initiated_on": TODAY}
        return {"ok": True, "order_id": order_id, "status": "cancelled", "refund_amount_inr": order["amount_inr"]}

    def handoff_to_human(self, reason):
        return {"ok": True, "queue": "human", "reason": reason}

    def table(self):
        return {"get_order": self.get_order, "track_shipment": self.track_shipment,
                "get_refund_status": self.get_refund_status, "get_policy": self.get_policy,
                "cancel_order": self.cancel_order, "handoff_to_human": self.handoff_to_human}


AGENT_RULES = f"""\
# Role
You are the controller of the order desk at Kartly, an Indian online shop. You resolve one customer ticket.
You only write JSON. The Kartly program reads it, runs the command you name and sends you back an observation.
You know nothing about an order until an observation tells you. Today is {TODAY}.

# Commands the Kartly program can run
- get_order, arguments {{"order_id": "KRT-..."}}: the full order record, with days_since_delivery
- track_shipment, arguments {{"order_id": "KRT-..."}}: courier, tracking id and delivery dates
- get_refund_status, arguments {{"order_id": "KRT-..."}}: the refund record, or null if there is none
- get_policy, arguments {{"topic": "cancel" | "return" | "refund" | "cancelled_refund" | "delivery"}}: the policy text
- cancel_order, arguments {{"order_id": "KRT-..."}}: really cancels the order; only when the customer asks to cancel
- handoff_to_human, arguments {{"reason": "..."}}: puts the ticket in the queue for a person

# How to decide
1. The ticket has no order id, or get_order says "order not found": ASK_ORDER_ID.
2. Otherwise run get_order first, then follow what the customer wants:
- Where the order is, its status or arrival date: SHARE_STATUS, whatever the status.
- The status of a refund ("where is my refund", "has it been processed"): SHARE_STATUS, even if no refund exists (say so).
- To cancel the order:
  - placed or packed: run cancel_order; after it returns ok true, CANCEL_ORDER
  - shipped, or delivered with days_since_delivery 7 or less: OFFER_RETURN
  - already cancelled: SHARE_STATUS
  - delivered with days_since_delivery above 7: ESCALATE
- To get a refund (money back):
  - the order already has a refund record: SHARE_STATUS
  - delivered, days_since_delivery 7 or less, amount_inr 5000 or less, no refund record: START_REFUND
  - anything else: ESCALATE
3. Anything else, or if you are unsure: ESCALATE.

# Output
Write exactly one JSON object per turn, in one of these two shapes:
{{"thought": "<one short sentence>", "action": "<command>", "arguments": {{...}}}}
{{"final": {{"action": "<final action>", "reply": "<message to the customer>"}}}}
The final action is one of: {", ".join(ACTIONS)}.

# Rules for the reply
- Two or three short, polite sentences in plain English, at most 60 words.
- Use only order ids, amounts and dates that appear in the observations. Write amounts like ₹1299 and dates as YYYY-MM-DD.
- Never guess or calculate a date or an amount, and never leave a placeholder such as [amount].
- A refund's initiated_on is the day it was started, not the day it was credited. eta is an estimate.
- Do not promise timings ("soon", "in a few days") that no observation states.
- Say something was cancelled only after cancel_order returned ok true.
- For ESCALATE, say that a colleague will review the request and reply within 24 hours. Do not promise a result."""

FIRST_STEP = ("Write the next step as one JSON object. If the ticket has an order id, the next step is the "
              "command get_order.")
NEXT_STEP = 'Write the next step as one JSON object: a command, or the final answer wrapped in "final".'


class AgentResult(BaseModel):
    action: Literal["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
    reply: str
    steps: list[dict] = []
    observations: list[dict] = []
    needs_human: bool = False
    decided_by: str = "ai"
    calls: list[dict] = []          # one row per model call: tokens, cost, latency, replayed
    thoughts: list[str] = []        # the agent's own one-line notes (shown, but never used as evidence)


def read_final(step):
    if "final" in step:
        return step["final"]
    name = step.get("action")
    return step if isinstance(name, str) and name in ACTIONS else None


def final_problem(final, has_order_id, steps):
    action = final.get("action") if isinstance(final, dict) else None
    if not isinstance(action, str) or action not in ACTIONS:
        return f"final.action must be one of {', '.join(ACTIONS)}"
    if has_order_id and not any(s["action"] == "get_order" for s in steps) and action != "ESCALATE":
        return "You must call get_order before giving a final answer."
    reply = final.get("reply")
    if action != "ASK_ORDER_ID" and not (isinstance(reply, str) and reply.strip()):
        return "final.reply must be a non-empty text"
    return None


def run_agent(ticket_text, model, orders, call, max_steps=6) -> tuple[AgentResult, Tools]:
    """Run the loop on a sandbox of `orders`. Returns the result and the sandbox (with any proposed changes)."""
    tools = Tools(orders)
    table = tools.table()
    messages = [{"role": "system", "content": AGENT_RULES},
                {"role": "user", "content": f"Customer ticket:\n{ticket_text}\n\n{FIRST_STEP}"}]
    has_order_id = re.search(r"KRT-\d{6}", ticket_text, flags=re.IGNORECASE) is not None
    steps, calls, thoughts = [], [], []

    def finish(action, reply, decided_by="ai"):
        return AgentResult(action=action, reply=reply, steps=steps, observations=[s["observation"] for s in steps],
                           needs_human=action == "ESCALATE", decided_by=decided_by, calls=calls, thoughts=thoughts)

    for _ in range(max_steps):
        try:
            reply = call(messages, model, max_tokens=1000, call_id="agent")
            content = reply["content"]
            calls.append({k: reply.get(k) for k in ("prompt_tokens", "completion_tokens", "latency_ms", "cost_usd")}
                         | {"replayed": bool(reply.get("cached")), "model": model})
        except BadRequestError:
            content = ""
        except Exception as err:
            return finish("ESCALATE", HOLDING_REPLY, f"fallback: {type(err).__name__}"), tools
        if content:
            messages.append({"role": "assistant", "content": content})
        try:
            step = json.loads(content)
        except json.JSONDecodeError:
            step = None
        if not isinstance(step, dict):
            observation = {"error": "reply was not valid JSON"}
        elif (final := read_final(step)) is not None or "final" in step:
            problem = final_problem(final, has_order_id, steps)
            if problem is None:
                action = final["action"]
                return finish(action, ASK_ID_REPLY if action == "ASK_ORDER_ID" else final["reply"]), tools
            observation = {"error": problem}
        else:
            if isinstance(step.get("thought"), str):
                thoughts.append(step["thought"][:200])
            name, arguments = step.get("action"), step.get("arguments", {})
            if not isinstance(name, str) or name not in table:
                observation = {"error": f"unknown tool {name!r}; valid tools: {', '.join(table)}"}
            else:
                try:
                    observation = table[name](**arguments) if isinstance(arguments, dict) else {"error": "bad arguments"}
                except (TypeError, ValueError) as err:
                    observation = {"error": f"bad arguments: {err}"}
                else:
                    steps.append({"action": name, "arguments": arguments, "observation": observation})
        messages.append({"role": "user",
                         "content": f"Observation: {json.dumps(observation, ensure_ascii=False)}\n\n{NEXT_STEP}"})
    return finish("ESCALATE", HOLDING_REPLY, "fallback: step limit"), tools
