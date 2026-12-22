"""TicketSense: customer chat, human review queue, decision records and dashboards (simulation).

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
from datetime import timezone
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from charts import bars, columns_hist, grouped_bars, heatmap, scatter  # noqa: E402
from ticketsense.access import chat_allowed, check_login  # noqa: E402
from ticketsense.classifier import LABELS  # noqa: E402
from ticketsense.config import get_settings  # noqa: E402
from ticketsense.data_pipeline import load_processed  # noqa: E402
from ticketsense.kartly import HOLDING_REPLY  # noqa: E402
from ticketsense.llm import LLM  # noqa: E402
from ticketsense.pipeline import process_ticket, review  # noqa: E402
from ticketsense.store import Store  # noqa: E402

st.set_page_config(page_title="TicketSense", page_icon="🎫", layout="wide")


# --- shared resources ---------------------------------------------------------------------------------------
@st.cache_resource
def resources():
    settings = get_settings()
    store = Store(settings.database_url)
    llm = LLM(settings)
    if not store.runs("simulation"):                 # first start (or fresh disk): rebuild from saved answers
        from ticketsense import simulate
        simulate.main(["--keep"] if store.tickets(limit=1) else [])
    return settings, store, llm


settings, store, llm = resources()
data = load_processed()
quality = json.loads((ROOT / "reports" / "data_quality.json").read_text(encoding="utf8"))


def latest_run():
    runs = store.runs("simulation")
    return runs[-1] if runs else None


STATUS_LABEL = {"sent": "✅ Sent automatically", "pending_analyst": "🟡 Waiting for analyst",
                "pending_manager": "🟠 Waiting for manager", "closed": "☑️ Closed by reviewer"}


# --- decision record ----------------------------------------------------------------------------------------
MONEY_ACTIONS = ("CANCEL_ORDER", "START_REFUND")


def utc(ts) -> str:
    """Review times are stored in UTC; show them labelled so nobody reads them as local time."""
    if ts is None:
        return ""
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.astimezone(timezone.utc)
    return f"{str(ts)[:16]} UTC"


def review_table(rows, cols):
    """Review rows for display, with the time column labelled UTC."""
    df = pd.DataFrame([{("time (UTC)" if k == "created_at" else k): (utc(r[k])[:-4] if k == "created_at" else r[k])
                        for k in cols} for r in rows])
    return df


def order_change_line(ticket):
    """Whether an approved cancellation or refund was actually written to the order records."""
    if ticket.get("action") not in MONEY_ACTIONS or not ticket.get("order_id"):
        return None
    if ticket.get("executed"):
        return f"✅ Applied to order {ticket['order_id']} after approval"
    if ticket["status"] == "closed":
        return f"⛔ Not applied: the reviewer rejected it, so order {ticket['order_id']} is unchanged"
    return f"⏸️ Not applied yet: order {ticket['order_id']} changes only after the manager approves"


def render_record(rec, reviews=None, ticket=None):
    """Why the system did what it did, built from what it actually did (not from the model's own story).
    `ticket` is the live database row: its status and order change are current, while `rec` is the record
    written when the ticket arrived."""
    c = rec["classification"]
    cols = st.columns(4)
    cols[0].metric("Intent", rec["intent"], c["confidence"] + " confidence", delta_color="off")
    cols[1].metric("Action", rec["action"])
    cols[2].metric("Tokens", f"{rec['totals']['tokens']:,}")
    cols[3].metric("Cost", f"${rec['totals']['cost_usd']:.5f}")
    status = ticket["status"] if ticket else rec["status"]
    st.markdown(f"**Status:** {STATUS_LABEL.get(status, status)}")
    change = order_change_line(ticket) if ticket else None
    if change:
        st.markdown(f"**Order change:** {change}")
        current = store.order(ticket["order_id"])
        if current:
            with st.expander(f"Order {ticket['order_id']} as it is now"):
                st.json(current)

    st.markdown("**Why, step by step**")
    for line in rec["explanation"]:
        st.markdown(f"- {line}")

    if rec.get("verification"):
        v = rec["verification"]
        st.markdown("**Checks**")
        st.dataframe(pd.DataFrame([{"layer": x["layer"], "check": x["name"], "result": "✅ pass" if x["passed"] else "❌ fail",
                                    "detail": x["detail"]} for x in v["checks"]]), hide_index=True, width="stretch")
        if v["citations"]:
            st.markdown("**Citations: where each fact in the reply came from**")
            st.dataframe(pd.DataFrame([{"fact": x["fact"], "type": x["type"],
                                        "source": f"step {x['source']['step']}: {x['source']['tool']} → {x['source']['field']}"
                                        if x["source"] and x["source"].get("step") else
                                        (f"{x['source']['tool']} → {x['source']['field']}" if x["source"] else "❌ not found")}
                                       for x in v["citations"]]), hide_index=True, width="stretch")
    j = rec.get("judge")
    if j:
        st.markdown(f"**Judge ({j['model']}):** {j['verdict']} · {j['confidence']} confidence · run because: {j.get('why_run', '')}")
        if j["issues"]:
            st.markdown("Issues: " + "; ".join(j["issues"]))
        if j.get("reasoning"):
            st.caption(j["reasoning"])
    if rec.get("agent"):
        with st.expander("Agent tool calls and results"):
            for i, s in enumerate(rec["agent"]["steps"], 1):
                st.markdown(f"**{i}. {s['action']}** `{json.dumps(s['arguments'])}`")
                st.json(s["observation"], expanded=False)
            if rec["agent"]["thoughts"]:
                st.caption("Agent's own notes (shown for context, never used as evidence): " + " | ".join(rec["agent"]["thoughts"]))
    with st.expander("Model calls, tokens and cost"):
        calls = [{"step": "classify", **{k: c[k] for k in ("model", "prompt_tokens", "completion_tokens", "latency_ms", "cost_usd", "replayed")}}]
        calls += [{"step": f"agent {i}", **x} for i, x in enumerate((rec.get("agent") or {}).get("calls", []), 1)]
        if j:
            calls.append({"step": "judge", **{k: j[k] for k in ("model", "prompt_tokens", "completion_tokens", "latency_ms", "cost_usd", "replayed")}})
        st.dataframe(pd.DataFrame(calls), hide_index=True, width="stretch")
        st.caption("replayed = answered from a saved real model answer (no new API call).")
    if reviews:
        st.markdown("**Review history**")
        st.dataframe(review_table(reviews, ("created_at", "role", "reviewer", "decision", "note")),
                     hide_index=True, width="stretch")


# --- pages --------------------------------------------------------------------------------------------------
def page_chat():
    st.header("Customer chat")
    st.caption("A simulation of Kartly's order desk. Presets are real dataset tickets answered from saved model answers.")
    presets = {f"{t['ticket_id']} · {t['text']}": t["text"] for t in data["agent_set"] + data["dev"]}
    live = llm.mode == "live"
    choice = st.selectbox("Pick a ticket", ["(type your own)"] + list(presets))
    text = st.text_area("Message", value="" if choice == "(type your own)" else presets[choice], max_chars=2000,
                        disabled=choice != "(type your own)" and not live)
    if choice == "(type your own)" and not live:
        st.info("Typed messages need live mode (TS_LLM_MODE=live), which is off in this simulation. "
                "A typed message will most likely be answered with the holding reply and sent to the analyst.")
    sent = st.session_state.get("chat_count", 0)
    left_note = st.empty()                       # filled after a send is counted, so the number is current
    if st.button("Send", type="primary", disabled=not text.strip()):
        decision = chat_allowed(store, settings, sent)
        if not decision.ok:
            st.warning(decision.message)
        else:
            st.session_state["chat_count"] = sent + 1
            with st.spinner("Checking the order and verifying the reply..."):
                rec = process_ticket(text, llm, store, settings, source="replay" if not live else "live")
            st.session_state["last_rec"] = rec
    sent = st.session_state.get("chat_count", 0)
    left_note.caption(f"{max(0, settings.chat_session_cap - sent)} of {settings.chat_session_cap} demo messages left in this visit.")
    rec = st.session_state.get("last_rec")
    if rec:
        st.chat_message("user").write(rec["text"])
        st.chat_message("assistant").write(rec["reply_sent"])
        if rec["status"] != "sent":
            st.caption("The customer got the holding reply; a person will finish this ticket.")
        with st.expander("Why this answer?", expanded=True):
            render_record(rec)


def login(role):
    """Show a login form unless this session is already logged in as `role`. Limits wrong guesses."""
    if st.session_state.get("role") == role:
        return True
    with st.form(f"login-{role}"):
        pw = st.text_input(f"{role.title()} password", type="password")
        if st.form_submit_button("Log in"):
            failures = st.session_state.get("login_failures", 0)
            decision = check_login(store, settings, role, pw, failures)
            if decision.ok:
                st.session_state["role"] = role
                st.session_state["login_failures"] = 0
                st.rerun()
            if decision.message == "Wrong password.":
                st.session_state["login_failures"] = failures + 1
            st.error(decision.message)
    return False


def reviewer_gate(purpose):
    """Pages that show individual tickets or reviewer notes need a reviewer login (either role)."""
    if st.session_state.get("role"):
        return True
    st.info(f"{purpose} is for reviewers. Log in as the analyst or the manager.")
    role = st.radio("Log in as", ["analyst", "manager"], horizontal=True, key=f"gate-{purpose}")
    return login(role)


def page_review():
    st.header("Review queue")
    role = st.radio("I am the", ["analyst", "manager"], horizontal=True)
    if not login(role):
        return
    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])
    name = st.text_input("Your name (recorded with each decision)", value=role.title())
    queue = store.queue(role)
    st.caption(f"{len(queue)} ticket(s) waiting. Analysts handle failed or uncertain tickets and recommend on money "
               "tickets; the manager makes the final call on anything that moves money. Analysts also check a random "
               "5% of replies that were sent automatically.")
    for t in queue:
        rec = t["record"]
        tag = "🎲 5% sample check" if t.get("queue") == "sample" else ("💰 money" if t["money"] else "")
        with st.expander(f"{t['ticket_id']} · {rec['intent']} → {rec['action']} {tag}"):
            st.markdown(f"> {rec['text']}")
            st.markdown("**Why it is here:** " + ("; ".join(rec["routing_reasons"]) or "random quality check"))
            history = store.reviews(t["ticket_id"])
            recs = [r for r in history if r["role"] == "analyst" and r["decision"].startswith("recommend_")]
            if role == "manager" and recs:
                r = recs[-1]
                verdict = "approve" if r["decision"] == "recommend_approve" else "reject"
                box = st.success if verdict == "approve" else st.warning
                box(f"**Analyst recommends: {verdict}** ({r['reviewer']}, {utc(r['created_at'])})"
                    + (f"\n\nNote: {r['note']}" if r.get("note") else ""))
            st.markdown("**Proposed reply:**")
            st.info(rec["proposed_reply"])
            if t.get("queue") == "sample":
                st.markdown("**Reply already sent:** " + (t["reply_sent"] or ""))
                c1, c2 = st.columns(2)
                if c1.button("Correct", key=f"sc-{t['ticket_id']}"):
                    st.session_state["flash"] = ("success", f"{t['ticket_id']}: " + review(store, settings, t["ticket_id"], role, name, "sample_correct"))
                    st.rerun()
                if c2.button("Incorrect", key=f"si-{t['ticket_id']}"):
                    st.session_state["flash"] = ("warning", f"{t['ticket_id']}: " + review(store, settings, t["ticket_id"], role, name, "sample_incorrect"))
                    st.rerun()
            else:
                default = "" if rec["proposed_reply"] == HOLDING_REPLY else rec["proposed_reply"]
                reply = st.text_area("Reply to send (edit if needed; it is verified again)", value=default,
                                     key=f"r-{t['ticket_id']}")
                note = st.text_input("Note", key=f"n-{t['ticket_id']}")
                if role == "analyst" and t["money"]:
                    options = {"Recommend approve": "recommend_approve", "Recommend reject": "recommend_reject"}
                else:
                    options = {"Approve and send": "approve" if reply.strip() == default else "edit",
                               "Reject (no change to the order)": "reject"}
                cols = st.columns(len(options))
                for col, (label, decision) in zip(cols, options.items()):
                    if col.button(label, key=f"{decision}-{t['ticket_id']}"):
                        try:
                            outcome = review(store, settings, t["ticket_id"], role, name, decision, reply, note)
                            kind = "warning" if "not done" in outcome or "reject" in outcome else "success"
                            st.session_state["flash"] = (kind, f"{t['ticket_id']}: {outcome}")
                            st.rerun()
                        except ValueError as err:
                            st.error(str(err))
            render_record(rec, history, t)


def page_tickets():
    st.header("Tickets and decision records")
    if not reviewer_gate("This page"):
        return
    rows = store.tickets()
    if not rows:
        st.info("No tickets yet.")
        return
    df = pd.DataFrame([{k: r[k] for k in ("ticket_id", "source", "intent", "action", "status", "money", "sample_check",
                                          "tokens", "cost_usd")} for r in rows])
    status = st.multiselect("Status", sorted(df["status"].unique()), default=sorted(df["status"].unique()))
    view = df[df["status"].isin(status)]
    st.dataframe(view, hide_index=True, width="stretch")
    pick = st.selectbox("Open a ticket", view["ticket_id"])
    if pick:
        t = store.ticket(pick)
        st.markdown(f"> {t['record']['text']}")
        st.markdown("**Reply sent:** " + (t["reply_sent"] or ""))
        render_record(t["record"], store.reviews(pick), t)


def page_dashboards():
    st.header("Dashboards")
    run = latest_run()
    if not run:
        st.info("Run `python -m ticketsense.simulate` first.")
        return
    s, rows = run["summary"], run["rows"]
    a, cal = s["agent"], s["judge_calibration"]
    st.caption(f"Simulation run {s['run_id']} · mode: {s['mode']} · "
               f"{s['usage']['replayed_calls']} replayed and {s['usage']['live_calls']} live model calls")
    tabs = st.tabs(["Quality", "Verification", "Cost and tokens", "Latency", "Operations"])

    with tabs[0]:
        test = [c for c in s["classifier"] if c["split"] == "TEST"]
        k = st.columns(4)
        best = max(test, key=lambda c: c["accuracy"])
        k[0].metric("Intent accuracy, TEST", f"{best['accuracy']:.3f}", f"target 0.85 · {best['model'].split('/')[-1]}", delta_color="off")
        k[1].metric("Agent action accuracy", f"{a['action_accuracy']:.3f}", "target 0.80", delta_color="off")
        k[2].metric("Unverified facts sent", a["unverified_sent"], "target 0", delta_color="off")
        k[3].metric("Policy violations", a["policy_violations"], "target 0", delta_color="off")
        st.caption("Accuracy = correct ÷ total. With 60 TEST tickets one ticket moves accuracy by 1.7 points; "
                   "with 32 agent tickets, by 3.1 points.")
        cat = pd.DataFrame([{"category": k2, "model": c["model"].split("/")[-1], "accuracy": v}
                            for c in test for k2, v in c["per_category"].items()])
        grouped_bars(cat, "accuracy", "category", "model", "cat", "TEST accuracy per category", domain=[0, 1])
        rec_df = pd.DataFrame([{"label": l, "model": c["model"].split("/")[-1], "recall": c["recall"].get(l)}
                               for c in test for l in LABELS])
        grouped_bars(rec_df, "recall", "label", "model", "recall", "TEST recall per intent", domain=[0, 1])
        cls = pd.DataFrame(rows["classifier"])
        large = cls[(cls["split"] == "TEST") & (cls["model"].str.contains("120b"))]
        cm = large.groupby(["gold", "pred"]).size().reset_index(name="tickets")
        heatmap(cm, "pred", "gold", "tickets", "cm", "Confusion matrix, TEST, gpt-oss-120b (rows: true intent)", sort=LABELS)

    with tabs[1]:
        k = st.columns(4)
        k[0].metric("Verification failed", a["verify_failed"], f"of {a['n']} agent tickets", delta_color="off")
        k[1].metric("Judge said fail", a["judge_fail"], delta_color="off")
        k[2].metric("Damaged replies caught", f"{cal['combined_catch_rate']:.0%}", f"n = {cal['bad_replies']}", delta_color="off")
        k[3].metric("Judge false alarms", f"{cal['judge_false_alarm_rate']:.0%}", f"n = {cal['good_replies']} good replies", delta_color="off")
        st.markdown("**Who catches what.** Replies were damaged on purpose (known wrong), then checked by the code "
                    "layers and the judge. Code catches wrong facts for certain; the judge catches what code cannot see.")
        byk = pd.DataFrame([{"damage": k2, "layer": layer, "caught": v[col] / v["n"]}
                            for k2, v in cal["by_kind"].items()
                            for layer, col in (("code checks", "code"), ("LLM judge", "judge"), ("either", "either"))])
        grouped_bars(byk, "caught", "damage", "layer", "byk", "Share of damaged replies caught, by layer", fmt=".0%", domain=[0, 1])
        st.caption(f"Small samples ({cal['bad_replies']} damaged, {cal['good_replies']} good replies): treat rates as rough.")
        st.dataframe(pd.DataFrame(rows["judge"])[["ticket_id", "kind", "label", "caught_by_code", "caught_by_judge", "code_problem", "judge_issues"]],
                     hide_index=True, width="stretch")

    with tabs[2]:
        pts = [{"config": f"{c['version'].split('-')[0]} {c['split']}", "prompt": c["version"], "model": c["model"].split("/")[-1],
                "accuracy": c["accuracy"], "cost_per_1k": c["cost_per_1k"],
                "label_pos": "below" if (c["version"], c["split"]) == ("v1-zero", "DEV") else "above"}
               for c in s["classifier"]]
        scatter(pd.DataFrame(pts), "cost_per_1k", "accuracy", "model", "config", "acc",
                "Classifier: accuracy against cost per 1,000 tickets", x_title="cost per 1,000 tickets (USD)", y_title="accuracy")
        st.caption("v1 = zero-shot, v2 = few-shot, v3 = reasoning first. DEV points: 30 tickets; TEST points: 60 tickets. "
                   "The few-shot prompt cost 40% more than zero-shot with no accuracy gain.")
        k = st.columns(3)
        k[0].metric("Agent tickets: cost per 1,000, no judge", f"${a['cost_per_1k_without_judge']:.2f}")
        k[1].metric("With judge on every reply", f"${a['cost_per_1k_with_judge']:.2f}")
        k[2].metric("Judge share of cost", f"{a['judge_cost_usd'] / a['cost_usd']:.0%}" if a["cost_usd"] else "-")
        st.caption("Groq list prices; the free plan costs $0. The judge model (Qwen) has higher output prices, which is "
                   "why it runs only on risky replies in live use.")
        tok = pd.DataFrame([{"configuration": f"{c['version']} · {c['split']} · {c['model'].split('/')[-1]}",
                             "tokens per ticket": round(c["tokens_per_ticket"], 1)} for c in s["classifier"]])
        bars(tok, "tokens per ticket", "configuration", "tok", "Classifier tokens per ticket")

    with tabs[3]:
        lat = pd.DataFrame([{"configuration": f"{c['version']} · {c['split']} · {c['model'].split('/')[-1]}",
                             "percentile": p, "ms": c[f"{p}_ms"]} for c in s["classifier"] for p in ("p50", "p95")])
        grouped_bars(lat, "ms", "configuration", "percentile", "lat", "Classifier latency (ms)", fmt=",.0f")
        st.metric("Agent ticket end to end, p50 / p95", f"{a['p50_ms']:,.0f} / {a['p95_ms']:,.0f} ms")
        st.caption("Replayed answers report the latency measured when the answer was first generated.")

    with tabs[4]:
        tickets = store.tickets()
        df = pd.DataFrame([{"status": STATUS_LABEL.get(t["status"], t["status"]), "money": t["money"]} for t in tickets])
        if len(df):
            st_counts = df["status"].value_counts().reset_index()
            st_counts.columns = ["status", "tickets"]
            bars(st_counts, "tickets", "status", "status", "Where tickets are now")
        reasons = Counter()
        for t in tickets:
            for r in t["record"]["routing_reasons"]:
                reasons[r.split(":")[0]] += 1
        if reasons:
            bars(pd.DataFrame(reasons.most_common(), columns=["reason", "tickets"]), "tickets", "reason", "reasons",
                 "Why tickets went to a person")
        revs = store.reviews()
        k = st.columns(3)
        sampled = [t for t in tickets if t["sample_check"]]
        checked = [t for t in sampled if t["sample_result"]]
        wrong = sum(t["sample_result"] == "incorrect" for t in checked)
        k[0].metric("Reviewer decisions", len(revs))
        k[1].metric("5% sample: checked", f"{len(checked)} of {len(sampled)}")
        k[2].metric("Sample error rate", f"{wrong / len(checked):.0%}" if checked else "-", f"n = {len(checked)}", delta_color="off")
        if revs and st.session_state.get("role"):
            st.dataframe(review_table(revs, ("created_at", "ticket_id", "role", "reviewer", "decision", "note")),
                         hide_index=True, width="stretch")
        elif revs:
            st.caption("Log in as a reviewer to see individual decisions and notes.")


def page_data():
    st.header("Data")
    m, o = quality["messages"], quality["orders"]
    k = st.columns(4)
    k[0].metric("Messages", f"{m['rows']:,}")
    k[1].metric("Missing or blank values", sum(m["missing"].values()) + sum(m["blank"].values()))
    k[2].metric("Duplicates removed", f"{m['duplicates_after_normalising']:,}")
    k[3].metric("Conflicting labels", m["texts_with_conflicting_labels"])
    log = pd.DataFrame([{"step": x["step"], "rows out": x.get("rows_out") or 0} for x in quality["pipeline_log"]
                        if x.get("rows_out") is not None])
    bars(log, "rows out", "step", "pipe", "Rows after each pipeline step", sort=None)
    lab = pd.DataFrame(sorted(quality["labels_after_mapping"].items(), key=lambda x: -x[1]), columns=["label", "rows"])
    bars(lab, "rows", "label", "lab", "Rows per Kartly label after mapping (OTHER = 15 Bitext intents)")
    words = pd.DataFrame([{"words": int(k2), "messages": v} for k2, v in m["words"]["histogram"].items()])
    columns_hist(words, "words", "messages", "words", "Message length in words", x_title="words per message")
    flags = pd.DataFrame(list(m["language_flags"].items()), columns=["language feature", "messages"])
    bars(flags, "messages", "language feature", "flags", "Language features tagged in the dataset (kept on purpose)")
    st.subheader("Orders")
    stat = pd.DataFrame(list(o["by_status"].items()), columns=["status", "orders"])
    bars(stat, "orders", "status", "ostat", "Orders by status")
    days = pd.DataFrame([{"days since delivery": int(k2), "orders": v} for k2, v in o["delivered_days_ago"].items()])
    columns_hist(days, "days since delivery", "orders", "days", "Delivered orders against the 7-day return window",
                 rule=7, rule_label="7-day window")
    st.markdown("**Empty fields by order status** (expected: nothing is shipped or delivered yet for these orders)")
    st.dataframe(pd.DataFrame([{"field": f, **v} for f, v in o["empty_fields_by_status"].items()]).fillna(0),
                 hide_index=True, width="stretch")
    st.caption(f"Shipped or delivered orders with no tracking ID: {len(o['unexpected_missing_tracking'])}. "
               f"Orders over ₹5,000: {o['over_5000']}.")


PAGES = {"Customer chat": page_chat, "Review queue": page_review, "Tickets": page_tickets,
         "Dashboards": page_dashboards, "Data": page_data}
with st.sidebar:
    st.title("🎫 TicketSense")
    st.caption("LLM order desk for Kartly · simulation")
    page = st.radio("Go to", list(PAGES))
    st.divider()
    st.caption(f"Model calls: **{llm.mode}** mode" + (f" · {llm.live_calls_today()} live today" if llm.mode == "live" else ""))
    if st.session_state.get("role"):
        st.caption(f"Logged in as **{st.session_state['role']}**")
    if st.session_state.get("role") and st.button("Log out"):
        st.session_state.pop("role")
        st.rerun()
PAGES[page]()
