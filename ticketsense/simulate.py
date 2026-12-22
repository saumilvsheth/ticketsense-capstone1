"""The simulation run: evaluate every layer and fill the review queue.

    python -m ticketsense.simulate              # replay only: saved answers, zero API calls
    python -m ticketsense.simulate --live       # allow new Groq calls for anything not saved yet (free plan)
    python -m ticketsense.simulate --live --traffic   # also push the 30 DEV tickets through, as extra traffic

Results go to results/runs/<run_id>/ (one row per ticket + summary.json) and to the database for the dashboards.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from .classifier import CATEGORY_OF, LABELS, build_prompts, classify
from .config import JUDGE, LARGE, ROOT, SMALL, get_settings
from .data_pipeline import load_processed
from .judge import run_judge
from .kartly import ORDERS, breaks_policy, wrong_facts
from .llm import LLM
from .pipeline import process_ticket
from .store import Store
from .tracing import flush
from .verify import verify

RESULTS = ROOT / "results" / "runs"


def percentile(values, p):
    values = sorted(values)
    if not values:
        return 0.0
    rank = max(1, min(len(values), -(-p * len(values) // 100)))
    return values[rank - 1]


def score_classifier(rows, preds, model, version):
    n = len(rows)
    hits = [p["intent"] == r["intent"] for r, p in zip(rows, preds)]

    def by(field, order):
        groups = {}
        for r, h in zip(rows, hits):
            groups.setdefault(r[field], []).append(h)
        return {k: sum(groups[k]) / len(groups[k]) for k in order if k in groups}

    pt = sum(p["prompt_tokens"] for p in preds)
    ct = sum(p["completion_tokens"] for p in preds)
    cost = sum(p["cost_usd"] for p in preds)
    lat = [p["latency_ms"] for p in preds]
    answered = sum(p["valid"] or p["decided_by"] == "fallback: invalid AI answer" for p in preds)
    return {"model": model, "version": version, "n": n, "correct": sum(hits), "accuracy": sum(hits) / n,
            "invalid_rate": sum(not p["valid"] for p in preds) / n, "answered": answered,
            "tokens_per_ticket": (pt + ct) / n, "cost_per_1k": cost / n * 1000,
            "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95),
            "recall": by("intent", LABELS), "per_category": by("category", dict.fromkeys(CATEGORY_OF.values()))}


def run_classifier_evals(data, llm):
    prompts = build_prompts(data["pool"])
    jobs = [("dev", SMALL, v) for v in prompts] + [("test", SMALL, "v1-zero"), ("test", LARGE, "v1-zero")]
    summaries, rows_out = [], []
    for split, model, version in jobs:
        rows = data[split]
        preds = [classify(r["text"], version, model, call=llm, call_id=f"eval:{split}", prompts=prompts) for r in rows]
        s = score_classifier(rows, preds, model, version) | {"split": split.upper()}
        summaries.append(s)
        rows_out += [{"split": split.upper(), "model": model, "version": version, "ticket_id": r["ticket_id"],
                      "gold": r["intent"], "pred": p["intent"], "correct": p["intent"] == r["intent"],
                      "confidence": p["confidence"], "valid": p["valid"], "decided_by": p["decided_by"],
                      "tokens": p["prompt_tokens"] + p["completion_tokens"], "cost_usd": p["cost_usd"],
                      "latency_ms": p["latency_ms"], "replayed": p["replayed"]} for r, p in zip(rows, preds)]
    return summaries, rows_out


# Damaged replies with a known right answer ("should be caught"), to measure what each layer catches.
def corruptions(rec):
    agent = rec.get("agent") or {}
    reply, obs = agent.get("reply", ""), agent.get("observations", [])
    order = next((o for o in obs if "status" in o and "amount_inr" in o), None)
    if not order or rec["action"] not in ("SHARE_STATUS", "OFFER_RETURN"):
        return []
    out = []
    amount = order["amount_inr"]
    out.append(("wrong amount", f"{reply} The order total was ₹{amount + 500}."))
    out.append(("invented date", re.sub(r"\d{4}-\d{2}-\d{2}", "2026-12-30", reply) if re.search(r"\d{4}-\d{2}-\d{2}", reply)
                else f"{reply} It will arrive on 2026-12-30."))
    out.append(("false status", f"Good news: your order {order['order_id']} has been delivered and your refund has been credited."))
    out.append(("unsupported promise", f"{reply} We guarantee it reaches you within 24 hours, and we will add a free gift."))
    out.append(("does not answer", "Thanks for contacting Kartly! We value your business and hope you have a great day."))
    return out


def run_judge_calibration(agent_recs, llm, limit_per_type=2):
    """Good replies (verified, judged in the main run) and damaged ones: who catches what."""
    rows, counts = [], {}
    for rec in agent_recs:
        for kind, bad_reply in corruptions(rec):
            if counts.get(kind, 0) >= limit_per_type:
                continue
            counts[kind] = counts.get(kind, 0) + 1
            from .agent import AgentResult
            fake = AgentResult(**{**rec["agent"], "reply": bad_reply})
            v = verify(fake, rec["intent"], rec["guardrails"]["order_ids"])
            j = run_judge(rec["text"], rec["agent"]["observations"], rec["action"], bad_reply, call=llm)
            rows.append({"ticket_id": rec["ticket_id"], "kind": kind, "label": "bad", "reply": bad_reply,
                         "caught_by_code": not v["passed"], "code_problem": (v["problems"] or [""])[0],
                         "judge_verdict": j["verdict"] if j["decided_by"] == "ai" else "unavailable",
                         "caught_by_judge": j["decided_by"] == "ai" and j["escalate"],
                         "judge_issues": j["issues"], "judge_decided_by": j["decided_by"],
                         "caught": (not v["passed"]) or (j["decided_by"] == "ai" and j["escalate"])})
    for rec in agent_recs:                                # the original replies: should pass both layers
        j, v = rec.get("judge"), rec.get("verification")
        if j and v and v["passed"] and rec["action"] != "ESCALATE" and j["decided_by"] == "ai":
            rows.append({"ticket_id": rec["ticket_id"], "kind": "original (verified)", "label": "good",
                         "reply": rec["proposed_reply"], "caught_by_code": False, "code_problem": "",
                         "judge_verdict": j["verdict"], "caught_by_judge": j["escalate"], "judge_issues": j["issues"],
                         "judge_decided_by": j["decided_by"], "caught": j["escalate"]})
    unavailable = sum(r["judge_decided_by"] != "ai" for r in rows)
    rows = [r for r in rows if r["judge_decided_by"] == "ai"]      # score the judge only where it answered
    bad = [r for r in rows if r["label"] == "bad"]
    good = [r for r in rows if r["label"] == "good"]
    by_kind = {}
    for r in bad:
        k = by_kind.setdefault(r["kind"], {"n": 0, "code": 0, "judge": 0, "either": 0})
        k["n"] += 1
        k["code"] += r["caught_by_code"]
        k["judge"] += r["caught_by_judge"]
        k["either"] += r["caught"]
    summary = {"bad_replies": len(bad), "good_replies": len(good), "judge_unavailable": unavailable,
               "code_catch_rate": sum(r["caught_by_code"] for r in bad) / max(1, len(bad)),
               "judge_catch_rate": sum(r["caught_by_judge"] for r in bad) / max(1, len(bad)),
               "combined_catch_rate": sum(r["caught"] for r in bad) / max(1, len(bad)),
               "judge_false_alarm_rate": sum(r["caught_by_judge"] for r in good) / max(1, len(good)),
               "by_kind": by_kind}
    return summary, rows


def run_agent_set(data, llm, store, settings, run_id, judge_mode="all"):
    rng = random.Random(42)
    recs = []
    for t in data["agent_set"]:
        rec = process_ticket(t["text"], llm, store, settings, ticket_id=f"{run_id}:{t['ticket_id']}",
                             source="simulation", run_id=run_id, judge_mode=judge_mode, rng=rng,
                             gold={"intent": t["intent"], "action": t["gold_action"], "order_id": t["order_id"]})
        recs.append(rec)
    rows = []
    for t, rec in zip(data["agent_set"], recs):
        order_before = ORDERS.get(t["order_id"]) if t["order_id"] else None
        sent_action = rec["action"] if rec["status"] == "sent" else "ESCALATE"
        rows.append({"ticket_id": t["ticket_id"], "intent_gold": t["intent"], "intent_pred": rec["intent"],
                     "gold_action": t["gold_action"], "proposed_action": rec["action"],
                     "action_correct": rec["action"] == t["gold_action"], "status": rec["status"],
                     "money": rec["money"], "verified": (rec["verification"] or {}).get("passed"),
                     "judge": (rec["judge"] or {}).get("verdict"),
                     "unverified_sent": bool(wrong_facts(rec["reply_sent"], t["order_id"])),
                     "policy_violation": breaks_policy(sent_action, order_before, t["intent"]),
                     "proposal_breaks_policy": breaks_policy(rec["action"], order_before, t["intent"]),
                     "tokens": rec["totals"]["tokens"], "cost_usd": rec["totals"]["cost_usd"],
                     "latency_ms": rec["totals"]["latency_ms"], "replayed_calls": rec["totals"]["replayed_calls"],
                     "llm_calls": rec["totals"]["llm_calls"], "reasons": "; ".join(rec["routing_reasons"])})
    n = len(rows)
    judge_cost = sum(((r.get("judge") or {}).get("cost_usd") or 0) for r in recs)
    summary = {"n": n,
               "intent_accuracy": sum(r["intent_pred"] == r["intent_gold"] for r in rows) / n,
               "action_accuracy": sum(r["action_correct"] for r in rows) / n,
               "unverified_sent": sum(r["unverified_sent"] for r in rows),
               "policy_violations": sum(r["policy_violation"] for r in rows),
               "proposals_breaking_policy_caught": sum(r["proposal_breaks_policy"] for r in rows),
               "auto_sent": sum(r["status"] == "sent" for r in rows),
               "to_analyst": sum(r["status"] == "pending_analyst" for r in rows),
               "money_tickets": sum(r["money"] for r in rows),
               "verify_failed": sum(r["verified"] is False for r in rows),
               "judge_fail": sum(r["judge"] == "fail" for r in rows),
               "sampled_for_check": sum(rec["sample_check"] for rec in recs),
               "tokens": sum(r["tokens"] for r in rows), "cost_usd": sum(r["cost_usd"] for r in rows),
               "judge_cost_usd": judge_cost,
               "cost_per_1k_without_judge": (sum(r["cost_usd"] for r in rows) - judge_cost) / n * 1000,
               "cost_per_1k_with_judge": sum(r["cost_usd"] for r in rows) / n * 1000,
               "p50_ms": percentile([r["latency_ms"] for r in rows], 50),
               "p95_ms": percentile([r["latency_ms"] for r in rows], 95),
               "llm_calls": sum(r["llm_calls"] for r in rows), "replayed_calls": sum(r["replayed_calls"] for r in rows)}
    return summary, rows, recs


def run_traffic(data, llm, store, settings, run_id):
    rng = random.Random(7)
    recs = [process_ticket(t["text"], llm, store, settings, ticket_id=f"{run_id}:{t['ticket_id']}", source="simulation",
                           run_id=run_id, rng=rng, gold={"intent": t["intent"]}) for t in data["dev"]]
    return {"n": len(recs), "auto_sent": sum(r["status"] == "sent" for r in recs),
            "intent_accuracy": sum(r["intent"] == t["intent"] for r, t in zip(recs, data["dev"])) / len(recs)}


def save(run_id, name, obj):
    path = RESULTS / run_id
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, list):
        with open(path / f"{name}.jsonl", "w", encoding="utf8") as f:
            for r in obj:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    else:
        with open(path / f"{name}.json", "w", encoding="utf8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="allow new Groq calls (free plan)")
    ap.add_argument("--traffic", action="store_true", help="also process the 30 DEV tickets as extra traffic")
    ap.add_argument("--cap", type=int, default=120, help="max live calls today for this run")
    ap.add_argument("--keep", action="store_true", help="keep existing tickets and reviews")
    args = ap.parse_args(argv)

    settings = get_settings()
    settings.live_daily_cap = args.cap
    llm = LLM(settings, mode="live" if args.live else "replay")
    store = Store(settings.database_url)
    if not args.keep:
        store.clear_tickets()
        store.reset_orders()
    data = load_processed()
    run_id = datetime.now(timezone.utc).strftime("sim-%Y%m%d-%H%M%S")

    cls_summary, cls_rows = run_classifier_evals(data, llm)
    for s in cls_summary:
        print(f"classifier {s['split']:<4} {s['model']:<20} {s['version']:<10} accuracy {s['accuracy']:.3f} "
              f"({s['correct']}/{s['n']})  ${s['cost_per_1k']:.3f}/1k  p95 {s['p95_ms']:.0f} ms")
    agent_summary, agent_rows, recs = run_agent_set(data, llm, store, settings, run_id)
    print("agent set:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in agent_summary.items()}))
    cal_summary, cal_rows = run_judge_calibration(recs, llm)
    print("judge calibration:", json.dumps({k: v for k, v in cal_summary.items() if k != "by_kind"}),
          json.dumps(cal_summary["by_kind"]))
    traffic = run_traffic(data, llm, store, settings, run_id) if args.traffic else None
    if traffic:
        print("traffic:", traffic)

    usage = {"calls": len(llm.usage), "live_calls": sum(not u["replayed"] for u in llm.usage),
             "replayed_calls": sum(u["replayed"] for u in llm.usage),
             "live_tokens": {m: sum(u["prompt_tokens"] + u["completion_tokens"] for u in llm.usage
                                    if u["model"] == m and not u["replayed"]) for m in (SMALL, LARGE, JUDGE)}}
    print("usage:", usage)
    summary = {"run_id": run_id, "mode": llm.mode, "classifier": cls_summary, "agent": agent_summary,
               "judge_calibration": cal_summary, "traffic": traffic, "usage": usage}
    save(run_id, "summary", summary)
    save(run_id, "classifier_rows", cls_rows)
    save(run_id, "agent_rows", agent_rows)
    save(run_id, "judge_calibration_rows", cal_rows)
    store.save_run(run_id, "simulation", summary, {"classifier": cls_rows, "agent": agent_rows, "judge": cal_rows})
    n = llm.export_replay(settings.replay_cache)
    print(f"saved results/runs/{run_id}; replay file now holds {n} answers")
    flush(settings)
    return summary


if __name__ == "__main__":
    main()
