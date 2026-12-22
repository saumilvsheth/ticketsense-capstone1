"""The HTTP contract and the data pipeline outputs."""
import json

import pytest
from fastapi.testclient import TestClient

from ticketsense.api import make_app
from ticketsense.classifier import build_prompts
from ticketsense.config import ROOT
from ticketsense.data_pipeline import load_processed, norm

from conftest import FakeLLM, order_in


KEY = {"X-API-Key": "api-test-key"}


@pytest.fixture
def client(settings, store):
    return TestClient(make_app(settings, FakeLLM(fail=True), store), headers=KEY)


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.headers["X-Request-ID"]


@pytest.mark.parametrize("body", [{}, {"ticket_id": "T1", "text": ""}, {"ticket_id": "T1", "text": "x" * 2001},
                                  {"ticket_id": "T1", "text": "hi", "extra": 1}, {"ticket_id": "bad id!", "text": "hi"}])
def test_bad_input_is_422_with_request_id(client, body):
    r = client.post("/tickets", json=body)
    assert r.status_code == 422 and r.json()["request_id"] == r.headers["X-Request-ID"]


def test_model_down_is_200_needs_human(client):
    r = client.post("/tickets", json={"ticket_id": "T1", "text": "where is KRT-123456"})
    body = r.json()
    assert r.status_code == 200 and body["needs_human"] and body["action"] == "ESCALATE"
    assert body["request_id"] == r.headers["X-Request-ID"]


def test_happy_path_and_review_endpoints(settings, store):
    oid = order_in("shipped")
    llm = FakeLLM("track_order", agent_steps=[{"action": "get_order", "arguments": {"order_id": oid}},
                                              {"final": {"action": "SHARE_STATUS", "reply": f"Order {oid} has shipped."}}])
    c = TestClient(make_app(settings, llm, store), headers=KEY)
    r = c.post("/tickets", json={"ticket_id": "H1", "text": f"where is {oid}"}).json()
    assert r["action"] == "SHARE_STATUS" and not r["needs_human"] and oid in r["reply"]
    assert c.get("/queue/analyst").status_code == 401
    assert c.get("/queue/analyst", headers={"X-Reviewer-Key": "wrong"}).status_code == 401
    assert c.get("/queue/analyst", headers={"X-Reviewer-Key": "analyst-test-pass"}).status_code == 200
    rec = c.get("/tickets/H1", headers={"X-Reviewer-Key": "manager-test-pass"}).json()
    assert rec["record"]["verification"]["passed"]


def test_ticket_text_is_never_logged(client, caplog):
    caplog.set_level("INFO", logger="ticketsense.api")
    client.post("/tickets", json={"ticket_id": "T9", "text": "secret words where is KRT-123456"})
    out = [r.getMessage() for r in caplog.records if r.name == "ticketsense.api"]
    assert not any("secret words" in line for line in out)
    lines = [json.loads(l) for l in out if l.startswith("{")]
    assert sum(l.get("event") == "ticket_done" for l in lines) == 1


def test_api_key_required(settings, store):
    c = TestClient(make_app(settings, FakeLLM(fail=True), store))
    assert c.post("/tickets", json={"ticket_id": "T1", "text": "hi"}).status_code == 401
    assert c.post("/tickets", json={"ticket_id": "T1", "text": "hi"}, headers={"X-API-Key": "nope"}).status_code == 401
    assert c.get("/metrics").status_code == 401
    assert c.get("/healthz").status_code == 200                       # liveness stays open


def test_api_off_without_a_key_setting(settings, store):
    settings.api_key = None
    c = TestClient(make_app(settings, FakeLLM(fail=True), store), headers=KEY)
    assert c.post("/tickets", json={"ticket_id": "T1", "text": "hi"}).status_code == 503


def test_rate_limit(settings, store):
    settings.api_rate_per_minute = 3
    c = TestClient(make_app(settings, FakeLLM(fail=True), store), headers=KEY)
    codes = [c.get("/metrics").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    r = c.get("/metrics")
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0 and r.headers["X-Request-ID"]
    other = c.get("/metrics", headers={"X-Forwarded-For": "1.2.3.4, 9.9.9.9"})
    assert other.status_code == 200                                    # another client has its own window


def test_weak_reviewer_password_is_refused(settings, store):
    settings.analyst_password = "short"
    c = TestClient(make_app(settings, FakeLLM(fail=True), store), headers=KEY)
    assert c.get("/queue/analyst", headers={"X-Reviewer-Key": "short"}).status_code == 401


# --- data -------------------------------------------------------------------------------------------------
processed = (ROOT / "data" / "processed" / "test.jsonl").exists()


@pytest.mark.skipif(not processed, reason="run python -m ticketsense.data_pipeline first")
def test_splits_are_disjoint_and_stratified():
    d = load_processed()
    assert [len(d[k]) for k in ("dev", "test", "pool")] == [30, 60, 30]
    sets = {k: {norm(r["text"]) for r in d[k]} for k in ("dev", "test", "pool")}
    assert not (sets["dev"] & sets["test"] or sets["dev"] & sets["pool"] or sets["test"] & sets["pool"])
    assert all("{{" not in r["text"] for k in ("dev", "test", "pool") for r in d[k])


@pytest.mark.skipif(not processed, reason="run python -m ticketsense.data_pipeline first")
def test_no_test_ticket_in_any_prompt():
    d = load_processed()
    prompts = " ".join(build_prompts(d["pool"]).values()).lower()
    assert not [r["ticket_id"] for r in d["test"] if r["text"].lower() in prompts]
