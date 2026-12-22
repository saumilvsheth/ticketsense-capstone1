"""The TicketSense HTTP API.

POST /tickets            process one ticket (needs X-API-Key; always 200 with needs_human on a model failure)
GET  /tickets/{id}       the full decision record: why the system did what it did
GET  /queue/{role}       tickets waiting for an analyst or manager (needs X-Reviewer-Key)
POST /reviews/{id}       a reviewer's decision (needs X-Reviewer-Key)
GET  /metrics            totals for dashboards (needs X-API-Key)
GET  /healthz            liveness

Every response carries X-Request-ID. Exactly one JSON log line per request, never with ticket text.
Each client is limited to TS_API_RATE_PER_MINUTE requests a minute (429 with Retry-After when exceeded).
Without TS_API_KEY set, the key-protected endpoints are switched off (503), so a forgotten setting fails closed.
"""
from __future__ import annotations

import hmac
import json
import logging
import sys
import threading
import time
import uuid
from collections import deque
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings, get_settings, strong_enough
from .kartly import HOLDING_REPLY
from .llm import LLM
from .pipeline import process_ticket, review
from .store import Store

logger = logging.getLogger("ticketsense.api")
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


def log_json(**fields):
    logger.info(json.dumps(fields, ensure_ascii=False, default=str))


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_.:-]+$")
    text: str = Field(min_length=1, max_length=2000)


class TicketOut(BaseModel):
    request_id: str
    ticket_id: str
    intent: str
    action: str
    reply: str
    needs_human: bool
    status: str


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["analyst", "manager"]
    reviewer: str = Field(min_length=1, max_length=60)
    decision: Literal["approve", "edit", "reject", "recommend_approve", "recommend_reject",
                      "sample_correct", "sample_incorrect"]
    reply: str | None = Field(default=None, max_length=1000)
    note: str | None = Field(default=None, max_length=500)


def client_ip(request: Request) -> str:
    """The caller's address. Behind Render's proxy the real client is the last X-Forwarded-For entry
    (the one the proxy itself added); earlier entries can be forged by the caller."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Sliding one-minute window per client, in memory (one process; enough for a demo service)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self.lock:
            window = self.hits.setdefault(key, deque())
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.per_minute:
                return False, max(1, int(60 - (now - window[0])) + 1)
            window.append(now)
            if len(self.hits) > 10_000:                 # forget idle clients so memory stays bounded
                for k in [k for k, w in self.hits.items() if not w]:
                    del self.hits[k]
            return True, 0


def make_app(settings: Settings | None = None, llm=None, store: Store | None = None) -> FastAPI:
    settings = settings or get_settings()
    llm = llm or LLM(settings)
    store = store or Store(settings.database_url)
    app = FastAPI(title="TicketSense", version="1.0")
    limiter = RateLimiter(settings.api_rate_per_minute)

    def require_api_key(key):
        if not settings.api_key:
            raise HTTPException(status_code=503, detail="this endpoint is switched off (TS_API_KEY not set)")
        if not key or not hmac.compare_digest(key.encode(), settings.api_key.encode()):
            raise HTTPException(status_code=401, detail="API key missing or wrong")

    def require_role(role, key):
        expected = settings.analyst_password if role == "analyst" else settings.manager_password
        if not strong_enough(expected) or not key or not hmac.compare_digest(key.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="reviewer key missing or wrong")

    @app.middleware("http")
    async def request_id_header(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex[:8]
        t0 = time.perf_counter()
        if request.url.path != "/healthz":
            allowed, retry_after = limiter.allow(client_ip(request))
            if not allowed:
                log_json(event="rate_limited", request_id=request.state.request_id, path=request.url.path)
                return JSONResponse(status_code=429, content={"request_id": request.state.request_id,
                                                              "detail": "too many requests"},
                                    headers={"Retry-After": str(retry_after), "X-Request-ID": request.state.request_id})
        response = await call_next(request)
        response.headers["X-Request-ID"] = getattr(request.state, "ticket_request_id", request.state.request_id)
        if request.url.path != "/tickets" or response.status_code not in (200, 422):   # /tickets logs its own line
            log_json(event="request", request_id=request.state.request_id, path=request.url.path,
                     status=response.status_code, duration_ms=round((time.perf_counter() - t0) * 1000, 1))
        return response

    @app.exception_handler(RequestValidationError)
    async def rejected(request: Request, err: RequestValidationError):
        rid = request.state.request_id
        if request.url.path == "/tickets":
            log_json(event="ticket_rejected", request_id=rid, path=request.url.path, errors=len(err.errors()))
        return JSONResponse(status_code=422, content={"request_id": rid, "detail": jsonable_encoder(err.errors())})

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "llm_mode": llm.mode if hasattr(llm, "mode") else "custom"}

    @app.post("/tickets", response_model=TicketOut)
    def tickets(ticket: TicketIn, request: Request, response: Response, x_api_key: str | None = Header(default=None)):
        require_api_key(x_api_key)
        t0 = time.perf_counter()
        rid, error = request.state.request_id, None
        try:
            rec = process_ticket(ticket.text, llm, store, settings, ticket_id=ticket.ticket_id, source="api")
            rid = rec["request_id"]
            out = TicketOut(request_id=rid, ticket_id=ticket.ticket_id, intent=rec["intent"], action=rec["action"],
                            reply=rec["reply_sent"], needs_human=rec["status"] != "sent", status=rec["status"])
        except Exception as err:                                   # never a 500: a person takes over
            error = type(err).__name__
            out = TicketOut(request_id=rid, ticket_id=ticket.ticket_id, intent="OTHER", action="ESCALATE",
                            reply=HOLDING_REPLY, needs_human=True, status="pending_analyst")
        request.state.ticket_request_id = rid
        log_json(event="ticket_done", request_id=rid, ticket_id=ticket.ticket_id, intent=out.intent, action=out.action,
                 needs_human=out.needs_human, status=out.status, duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                 error=error)
        return out

    @app.get("/tickets/{ticket_id}")
    def ticket_record(ticket_id: str, x_reviewer_key: str | None = Header(default=None)):
        if not any(strong_enough(k) and x_reviewer_key and hmac.compare_digest(x_reviewer_key.encode(), k.encode())
                   for k in (settings.analyst_password, settings.manager_password)):
            raise HTTPException(status_code=401, detail="reviewer key missing or wrong")
        t = store.ticket(ticket_id)
        if t is None:
            raise HTTPException(status_code=404, detail="unknown ticket")
        return {"ticket": {k: v for k, v in t.items() if k != "record"}, "record": t["record"],
                "reviews": store.reviews(ticket_id)}

    @app.get("/queue/{role}")
    def queue(role: Literal["analyst", "manager"], x_reviewer_key: str | None = Header(default=None)):
        require_role(role, x_reviewer_key)
        return [{k: v for k, v in t.items() if k != "record"} for t in store.queue(role)]

    @app.post("/reviews/{ticket_id}")
    def post_review(ticket_id: str, body: ReviewIn, x_reviewer_key: str | None = Header(default=None)):
        require_role(body.role, x_reviewer_key)
        try:
            message = review(store, settings, ticket_id, body.role, body.reviewer, body.decision, body.reply, body.note)
        except ValueError as err:
            raise HTTPException(status_code=409, detail=str(err))
        return {"ticket_id": ticket_id, "result": message}

    @app.get("/metrics")
    def metrics(x_api_key: str | None = Header(default=None)):
        require_api_key(x_api_key)
        rows = store.tickets()
        n = len(rows) or 1
        return {"tickets": len(rows),
                "auto_sent_rate": sum(r["status"] == "sent" for r in rows) / n,
                "pending_analyst": sum(r["status"] == "pending_analyst" for r in rows),
                "pending_manager": sum(r["status"] == "pending_manager" for r in rows),
                "tokens": sum(r["tokens"] or 0 for r in rows),
                "cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 6)}

    return app



def create_app() -> FastAPI:
    """Entry point for uvicorn: `uvicorn ticketsense.api:create_app --factory`."""
    return make_app()
