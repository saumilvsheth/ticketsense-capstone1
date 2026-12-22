"""Login limits and chat limits for the public link."""
from ticketsense.access import SESSION_LOGIN_FAILURES, chat_allowed, check_login

from conftest import FakeLLM


def test_right_password_logs_in(settings, store):
    assert check_login(store, settings, "analyst", "analyst-test-pass", 0).ok
    assert not check_login(store, settings, "analyst", "manager-test-pass", 0).ok   # roles do not share passwords


def test_wrong_passwords_lock_the_role_for_everyone(settings, store):
    settings.login_max_failures = 3
    for _ in range(3):
        assert check_login(store, settings, "manager", "guess", 0).message == "Wrong password."
    locked = check_login(store, settings, "manager", "manager-test-pass", 0)
    assert not locked.ok and "paused" in locked.message                      # even the right password waits
    assert check_login(store, settings, "analyst", "analyst-test-pass", 0).ok   # the other role is unaffected


def test_session_limit(settings, store):
    d = check_login(store, settings, "analyst", "analyst-test-pass", SESSION_LOGIN_FAILURES)
    assert not d.ok and "this session" in d.message


def test_short_or_missing_passwords_switch_logins_off(settings, store):
    settings.analyst_password = "short"
    assert "at least" in check_login(store, settings, "analyst", "short", 0).message
    settings.manager_password = None
    assert "off" in check_login(store, settings, "manager", "", 0).message


def test_chat_limits(settings, store):
    from ticketsense.pipeline import process_ticket
    assert chat_allowed(store, settings, 0).ok
    assert not chat_allowed(store, settings, settings.chat_session_cap).ok
    settings.chat_hourly_cap = 2
    for _ in range(2):
        process_ticket("hello", FakeLLM("OTHER"), store, settings, source="replay")
    d = chat_allowed(store, settings, 0)
    assert not d.ok and "hourly" in d.message
    process_ticket("api ticket", FakeLLM("OTHER"), store, settings, source="api")   # API tickets have their own limit
    assert store.chat_tickets_since(60) == 2
