"""Storage: orders, tickets with their full decision records, reviews and evaluation runs.

SQLAlchemy Core, so the same code runs on a local SQLite file or a hosted Postgres (set DATABASE_URL).
Ticket text is stored masked (personal data removed) and never written to application logs.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, Integer, MetaData, String, Table, Text,
                        create_engine, func, insert, select, update)

from .kartly import ORDERS, TODAY, canonical

metadata = MetaData()

orders_t = Table("orders", metadata,
                 Column("order_id", String(20), primary_key=True),
                 Column("data", JSON, nullable=False),
                 Column("updated_at", DateTime(timezone=True)))

tickets_t = Table("tickets", metadata,
                  Column("ticket_id", String(40), primary_key=True),
                  Column("request_id", String(16), index=True),
                  Column("created_at", DateTime(timezone=True), index=True),
                  Column("source", String(20)),            # simulation | live | replay | api
                  Column("run_id", String(40), index=True),
                  Column("text", Text),                    # masked
                  Column("order_id", String(20)),
                  Column("intent", String(40)),
                  Column("action", String(20)),
                  Column("status", String(30), index=True),  # sent | pending_analyst | pending_manager | closed
                  Column("required_role", String(20)),
                  Column("money", Boolean, default=False),
                  Column("sample_check", Boolean, default=False),
                  Column("sample_result", String(20)),       # correct | incorrect
                  Column("reply_sent", Text),
                  Column("executed", Boolean, default=False),
                  Column("tokens", Integer),
                  Column("cost_usd", Float),
                  Column("latency_ms", Float),
                  Column("record", JSON))

reviews_t = Table("reviews", metadata,
                  Column("id", Integer, primary_key=True, autoincrement=True),
                  Column("ticket_id", String(40), index=True),
                  Column("created_at", DateTime(timezone=True)),
                  Column("role", String(20)),
                  Column("reviewer", String(60)),
                  Column("decision", String(30)),   # approve | edit | reject | recommend_approve | recommend_reject | sample_correct | sample_incorrect
                  Column("final_reply", Text),
                  Column("note", Text))

runs_t = Table("eval_runs", metadata,
               Column("run_id", String(40), primary_key=True),
               Column("created_at", DateTime(timezone=True)),
               Column("kind", String(30)),
               Column("summary", JSON),
               Column("rows", JSON))


logins_t = Table("failed_logins", metadata,
                 Column("id", Integer, primary_key=True, autoincrement=True),
                 Column("role", String(20), index=True),
                 Column("created_at", DateTime(timezone=True), index=True))


def now():
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, database_url: str):
        kwargs = {"connect_args": {"check_same_thread": False}} if database_url.startswith("sqlite") else {"pool_pre_ping": True}
        if database_url.startswith("sqlite:///"):
            from pathlib import Path
            Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(database_url, **kwargs)
        metadata.create_all(self.engine)
        with self.engine.begin() as c:
            if c.execute(select(func.count()).select_from(orders_t)).scalar() == 0:
                self.reset_orders(conn=c)

    # --- orders ----------------------------------------------------------------------------------------------
    def reset_orders(self, conn=None):
        def run(c):
            c.execute(orders_t.delete())
            c.execute(insert(orders_t), [{"order_id": oid, "data": copy.deepcopy(o), "updated_at": now()}
                                         for oid, o in ORDERS.items()])
        if conn is not None:
            run(conn)
        else:
            with self.engine.begin() as c:
                run(c)

    def orders(self) -> dict:
        with self.engine.connect() as c:
            return {r.order_id: canonical(r.data) for r in c.execute(select(orders_t))}

    def order(self, order_id: str) -> dict | None:
        """The current record of one order (after any approved change)."""
        with self.engine.connect() as c:
            r = c.execute(select(orders_t).where(orders_t.c.order_id == order_id)).first()
            return canonical(r.data) if r else None

    def apply_action(self, ticket_id: str) -> str:
        """Carry out an approved CANCEL_ORDER or START_REFUND on the real records, exactly once."""
        with self.engine.begin() as c:
            t = c.execute(select(tickets_t).where(tickets_t.c.ticket_id == ticket_id)).first()
            if t is None or t.executed or t.action not in ("CANCEL_ORDER", "START_REFUND") or not t.order_id:
                return "nothing to do"
            row = c.execute(select(orders_t).where(orders_t.c.order_id == t.order_id)).first()
            order = canonical(row.data)
            if t.action == "CANCEL_ORDER":
                if order["status"] not in ("placed", "packed"):
                    return f"not done: order is now {order['status']}"   # state changed since the proposal
                order["status"] = "cancelled"
            elif order["refund"] is not None:
                return "not done: a refund already exists"
            order["refund"] = {"status": "processing", "amount_inr": order["amount_inr"], "initiated_on": TODAY}
            c.execute(update(orders_t).where(orders_t.c.order_id == t.order_id).values(data=order, updated_at=now()))
            c.execute(update(tickets_t).where(tickets_t.c.ticket_id == ticket_id).values(executed=True))
            return "done"

    # --- tickets ---------------------------------------------------------------------------------------------
    def save_ticket(self, rec: dict):
        row = {"ticket_id": rec["ticket_id"], "request_id": rec["request_id"], "created_at": now(),
               "source": rec["source"], "run_id": rec.get("run_id"), "text": rec["text"],
               "order_id": rec.get("order_id"), "intent": rec["intent"], "action": rec["action"],
               "status": rec["status"], "required_role": rec.get("required_role"), "money": rec["money"],
               "sample_check": rec.get("sample_check", False), "reply_sent": rec["reply_sent"],
               "executed": False, "tokens": rec["totals"]["tokens"], "cost_usd": rec["totals"]["cost_usd"],
               "latency_ms": rec["totals"]["latency_ms"], "record": json.loads(json.dumps(rec, default=str))}
        with self.engine.begin() as c:
            c.execute(tickets_t.delete().where(tickets_t.c.ticket_id == rec["ticket_id"]))
            c.execute(insert(tickets_t), [row])

    def ticket(self, ticket_id):
        with self.engine.connect() as c:
            r = c.execute(select(tickets_t).where(tickets_t.c.ticket_id == ticket_id)).first()
            return dict(r._mapping) if r else None

    def tickets(self, limit=1000):
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(select(tickets_t).order_by(tickets_t.c.created_at.desc()).limit(limit))]

    def queue(self, role):
        """Tickets waiting for this role, plus (for analysts) sampled automatic replies to check."""
        with self.engine.connect() as c:
            q = select(tickets_t).where(tickets_t.c.status == f"pending_{role}")
            rows = [dict(r._mapping) for r in c.execute(q.order_by(tickets_t.c.created_at))]
            if role == "analyst":
                s = select(tickets_t).where(tickets_t.c.sample_check.is_(True), tickets_t.c.sample_result.is_(None))
                rows += [dict(r._mapping) | {"queue": "sample"} for r in c.execute(s)]
            return rows

    def reviews(self, ticket_id=None):
        with self.engine.connect() as c:
            q = select(reviews_t)
            if ticket_id:
                q = q.where(reviews_t.c.ticket_id == ticket_id)
            return [dict(r._mapping) for r in c.execute(q.order_by(reviews_t.c.created_at))]

    def add_review(self, ticket_id, role, reviewer, decision, final_reply=None, note=None, new_status=None,
                   sample_result=None, reply_sent=None):
        with self.engine.begin() as c:
            c.execute(insert(reviews_t), [{"ticket_id": ticket_id, "created_at": now(), "role": role,
                                           "reviewer": reviewer, "decision": decision, "final_reply": final_reply,
                                           "note": note}])
            values = {}
            if new_status:
                values["status"] = new_status
            if sample_result:
                values["sample_result"] = sample_result
            if reply_sent is not None:
                values["reply_sent"] = reply_sent
            if values:
                c.execute(update(tickets_t).where(tickets_t.c.ticket_id == ticket_id).values(**values))

    # --- evaluation runs -------------------------------------------------------------------------------------
    def save_run(self, run_id, kind, summary, rows):
        with self.engine.begin() as c:
            c.execute(runs_t.delete().where(runs_t.c.run_id == run_id))
            c.execute(insert(runs_t), [{"run_id": run_id, "created_at": now(), "kind": kind,
                                        "summary": json.loads(json.dumps(summary, default=str)),
                                        "rows": json.loads(json.dumps(rows, default=str))}])

    def runs(self, kind=None):
        with self.engine.connect() as c:
            q = select(runs_t)
            if kind:
                q = q.where(runs_t.c.kind == kind)
            return [dict(r._mapping) for r in c.execute(q.order_by(runs_t.c.created_at))]

    # --- abuse limits ----------------------------------------------------------------------------------------
    def chat_tickets_since(self, minutes: int) -> int:
        """Tickets submitted through the public chat in the last `minutes` (all visitors together)."""
        since = now() - timedelta(minutes=minutes)
        with self.engine.connect() as c:
            q = select(func.count()).select_from(tickets_t).where(
                tickets_t.c.source.in_(("replay", "live")), tickets_t.c.created_at >= since)
            return c.execute(q).scalar() or 0

    def record_failed_login(self, role: str):
        with self.engine.begin() as c:
            c.execute(insert(logins_t), [{"role": role, "created_at": now()}])

    def failed_logins_since(self, role: str, minutes: int) -> int:
        since = now() - timedelta(minutes=minutes)
        with self.engine.connect() as c:
            q = select(func.count()).select_from(logins_t).where(logins_t.c.role == role, logins_t.c.created_at >= since)
            return c.execute(q).scalar() or 0

    def clear_tickets(self):
        with self.engine.begin() as c:
            c.execute(tickets_t.delete())
            c.execute(reviews_t.delete())
