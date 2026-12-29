"""Access key and chat limits. Fakes only: no models, no network."""
import importlib
import os
import subprocess
import sys
import time
import types
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api import security
from app import config

KEY = "blue-giraffe-2027"


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def limiter(clock, ip_min=0, ip_day=0, all_min=0, all_day=0):
    return security.ChatLimiter(ip_min, ip_day, all_min, all_day, clock=clock)


# ---------- the limiter on its own ----------

def test_per_minute_limit_per_visitor_then_recovers():
    clock = Clock()
    chat = limiter(clock, ip_min=2)
    assert chat.check("a") is None
    assert chat.check("a") is None
    assert "too quickly" in chat.check("a")
    assert chat.check("b") is None  # another visitor is not affected
    clock.advance(61)
    assert chat.check("a") is None


def test_per_day_limit_per_visitor():
    clock = Clock()
    chat = limiter(clock, ip_day=3)
    for _ in range(3):
        assert chat.check("a") is None
    clock.advance(3600)
    assert "3 free questions" in chat.check("a")
    clock.advance(24 * 3600)
    assert chat.check("a") is None


def test_app_wide_limits_apply_to_everyone():
    clock = Clock()
    chat = limiter(clock, all_min=2, all_day=3)
    assert chat.check("a") is None
    assert chat.check("b") is None
    assert "busy" in chat.check("c")
    clock.advance(61)
    assert chat.check("c") is None
    clock.advance(61)
    assert "daily question limit" in chat.check("d")


def test_refused_questions_do_not_use_up_the_allowance():
    clock = Clock()
    chat = limiter(clock, ip_min=1, ip_day=2)
    assert chat.check("a") is None
    for _ in range(10):
        assert chat.check("a") is not None  # refused, not counted
    clock.advance(61)
    assert chat.check("a") is None  # second of two allowed
    clock.advance(61)
    assert chat.check("a") is not None  # the day limit of 2 is reached


def test_zero_means_no_limit():
    chat = limiter(Clock())
    for _ in range(500):
        assert chat.check("a") is None


# ---------- the API ----------

@pytest.fixture
def api(monkeypatch):
    for name, attr in {
        "app.llm.llm_provider": "get_llm",
        "app.generation.generator": "ResponseGenerator",
        "app.memory.conversation_memory": "ConversationMemory",
    }.items():
        module = types.ModuleType(name)
        setattr(module, attr, MagicMock())
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)
    module = importlib.import_module("api.main_api")
    monkeypatch.setattr(security, "chat_limiter", limiter(Clock(), ip_min=2, ip_day=3, all_day=100))
    monkeypatch.setattr(security, "auth_failures", security.SlidingWindows(600))
    monkeypatch.setattr(security, "guest_chat_limiter", limiter(Clock(), ip_min=3, ip_day=5))
    monkeypatch.setattr(security, "guest_uploads", security.SlidingWindows(24 * 3600))
    yield module
    module._executor.shutdown(wait=True, cancel_futures=True)
    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)


@pytest.fixture
def client(api):
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setattr(config, "ACCESS_KEY", KEY)


def stub_chat(api, monkeypatch):
    monkeypatch.setattr(api, "rag_chat", lambda query, session_id: {"answer": "ok", "sources": [], "citations": [], "timings": {}})
    monkeypatch.setattr(api, "rag_chat_stream", lambda query, session_id: iter([{"type": "done", "answer": "ok"}]))
    monkeypatch.setattr(api, "delete_document", MagicMock())
    monkeypatch.setattr(api, "ingest_urls", lambda urls: {"ingested": urls, "failed": [], "chunks": 1})
    monkeypatch.setattr(api, "clear_data", MagicMock())


PROTECTED = [
    ("post", "/ingest", {"json": {"urls": ["https://example.com"]}}),
    ("delete", "/documents?source=x", {}),
    ("post", "/clear", {}),
    ("get", "/upload/abc", {}),
    ("post", "/upload", {"files": {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}}),
]


@pytest.mark.parametrize("method,path,kwargs", PROTECTED)
def test_protected_actions_refuse_without_or_with_a_wrong_key(api, client, locked, monkeypatch, method, path, kwargs):
    stub_chat(api, monkeypatch)
    assert getattr(client, method)(path, **kwargs).status_code == 403
    wrong = getattr(client, method)(path, headers={"X-Access-Key": "nope"}, **kwargs)
    assert wrong.status_code == 403
    api.delete_document.assert_not_called()
    api.clear_data.assert_not_called()


def test_protected_actions_work_with_the_right_key(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    headers = {"X-Access-Key": KEY}
    assert client.delete("/documents?source=x", headers=headers).status_code == 200
    assert client.post("/ingest", json={"urls": ["https://example.com"]}, headers=headers).status_code == 200
    assert client.post("/clear", headers=headers).status_code == 200


def test_public_endpoints_need_no_key(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    monkeypatch.setattr(api.VectorStoreManager, "list_documents", staticmethod(lambda: []))
    monkeypatch.setattr(api.VectorStoreManager, "count", staticmethod(lambda: 0))
    assert client.get("/stats").status_code == 200
    assert client.post("/chat", json={"session_id": "s", "query": "q"}).status_code == 200


def test_with_no_key_configured_everything_is_open(api, client, monkeypatch):
    stub_chat(api, monkeypatch)  # the conftest fixture already switched the key off
    assert client.delete("/documents?source=x").status_code == 200
    for _ in range(10):  # and chat is not limited either
        assert client.post("/chat", json={"session_id": "s", "query": "q"}).status_code == 200


def test_chat_is_limited_without_a_key_but_not_with_one(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    body = {"session_id": "s", "query": "q"}
    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat/stream", json=body).status_code == 200
    refused = client.post("/chat/stream", json=body)
    assert refused.status_code == 429
    assert "too quickly" in refused.json()["detail"]
    for _ in range(10):
        assert client.post("/chat", json=body, headers={"X-Access-Key": KEY}).status_code == 200


def test_a_stale_key_does_not_block_chat_but_is_limited_like_a_visitor(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    body = {"session_id": "s", "query": "q"}
    stale = {"X-Access-Key": "old-key"}
    assert client.post("/chat", json=body, headers=stale).status_code == 200
    assert client.post("/chat", json=body, headers=stale).status_code == 200
    assert client.post("/chat", json=body, headers=stale).status_code == 429


def test_too_many_wrong_keys_are_blocked_even_for_the_right_key(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    monkeypatch.setattr(config, "AUTH_FAILURES_PER_10_MIN", 3)
    for _ in range(3):
        assert client.delete("/documents?source=x", headers={"X-Access-Key": "guess"}).status_code == 403
    blocked = client.delete("/documents?source=x", headers={"X-Access-Key": KEY})
    assert blocked.status_code == 429
    api.delete_document.assert_not_called()


def test_auth_check_reports_state(api, client, locked):
    def state(key=None):
        headers = {"X-Access-Key": key} if key else {}
        body = client.get("/auth/check", headers=headers).json()
        return body["key_required"], body["unlocked"], body["level"]

    assert state() == (True, False, "none")
    assert state(KEY) == (True, True, "owner")
    assert state("x") == (True, False, "none")


def test_auth_check_when_no_key_is_configured(client):
    body = client.get("/auth/check").json()
    assert (body["key_required"], body["unlocked"], body["level"]) == (False, True, "owner")


def test_cors_allows_the_key_header(api, client):
    response = client.options(
        "/documents?source=x",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "x-access-key",
        },
    )
    assert response.status_code == 200
    assert "x-access-key" in response.headers["access-control-allow-headers"].lower()


# ---------- visitor address ----------

class FakeRequest:
    def __init__(self, forwarded=None, host="10.0.0.1"):
        self.headers = {"x-forwarded-for": forwarded} if forwarded else {}
        self.client = types.SimpleNamespace(host=host)


def test_client_ip_ignores_the_header_when_no_proxy_is_trusted(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_COUNT", 0)
    assert security.client_ip(FakeRequest("1.2.3.4")) == "10.0.0.1"


def test_client_ip_uses_the_entry_our_proxy_added_not_the_forged_ones(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_COUNT", 1)
    # the visitor wrote "6.6.6.6"; our proxy appended the real address after it
    assert security.client_ip(FakeRequest("6.6.6.6, 203.0.113.9")) == "203.0.113.9"
    monkeypatch.setattr(config, "TRUSTED_PROXY_COUNT", 2)
    assert security.client_ip(FakeRequest("6.6.6.6, 203.0.113.9, 172.16.0.1")) == "203.0.113.9"


def test_client_ip_falls_back_to_the_connection_address(monkeypatch):
    monkeypatch.setattr(config, "TRUSTED_PROXY_COUNT", 1)
    assert security.client_ip(FakeRequest(None)) == "10.0.0.1"


# ---------- guest codes ----------

def code(name="alice", seconds=3600, key=KEY):
    return security.make_guest_code(name, int(time.time()) + seconds, key)


def header(value):
    return {"X-Access-Key": value}


def test_a_code_has_name_expiry_and_signature():
    made = security.make_guest_code("Alice", 1_900_000_000, KEY)
    name, expiry, signature = made.split(".")
    assert (name, expiry) == ("alice", "1900000000")
    assert len(signature) == security.SIGNATURE_LENGTH
    assert made == security.make_guest_code("alice", 1_900_000_000, KEY)  # same input, same code


@pytest.mark.parametrize("name", ["", "a b", "a.b", "x" * 33, "ünï"])
def test_bad_guest_names_are_refused(name):
    with pytest.raises(ValueError):
        security.make_guest_code(name, 1_900_000_000, KEY)


def test_a_code_cannot_be_made_without_a_key():
    with pytest.raises(ValueError):
        security.make_guest_code("alice", 1_900_000_000, "")


def test_read_code_accepts_a_genuine_code_and_rejects_changes(monkeypatch):
    monkeypatch.setattr(config, "BLOCKED_GUESTS", set())
    made = security.make_guest_code("alice", 2_000_000_000, KEY)
    access = security.read_guest_code(made, KEY, now=1_900_000_000)
    assert (access.level, access.name, access.expires_at) == ("guest", "alice", 2_000_000_000)

    name, expiry, signature = made.split(".")
    for forged in (
        f"bob.{expiry}.{signature}",            # another name
        f"{name}.{int(expiry) + 99999}.{signature}",  # a later date
        f"{name}.{expiry}.{signature[:-1]}0" if signature[-1] != "0" else f"{name}.{expiry}.{signature[:-1]}1",
        f"{name}.{expiry}",                      # no signature
        f"{name}.abc.{signature}",               # date is not a number
        f"{name}.{expiry}.{signature}.extra",
    ):
        refused = security.read_guest_code(forged, KEY, now=1_900_000_000)
        assert (refused.level, refused.reason) == ("none", "invalid"), forged


def test_a_code_made_with_another_key_is_invalid():
    other = security.make_guest_code("alice", 2_000_000_000, "some-other-key")
    assert security.read_guest_code(other, KEY, now=1_900_000_000).reason == "invalid"


def test_expired_and_blocked_codes_are_recognised_as_genuine_but_refused(monkeypatch):
    made = security.make_guest_code("alice", 2_000_000_000, KEY)
    expired = security.read_guest_code(made, KEY, now=2_000_000_000)  # the expiry moment itself is over
    assert (expired.level, expired.reason, expired.name) == ("none", "expired", "alice")
    monkeypatch.setattr(config, "BLOCKED_GUESTS", {"alice"})
    blocked = security.read_guest_code(made, KEY, now=1_900_000_000)
    assert (blocked.level, blocked.reason) == ("none", "blocked")


def test_a_guest_can_chat_upload_and_add_pages_but_not_delete_or_clear(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    guest = header(code())
    body = {"session_id": "s", "query": "q"}
    for _ in range(3):  # within the guest's own allowance
        assert client.post("/chat", json=body, headers=guest).status_code == 200
    assert client.post("/ingest", json={"urls": ["https://example.com"]}, headers=guest).status_code == 200
    assert client.get("/upload/abc", headers=guest).status_code == 404  # allowed in, the job just does not exist
    for method, path in (("delete", "/documents?source=x"), ("post", "/clear")):
        refused = getattr(client, method)(path, headers=guest)
        assert refused.status_code == 403
        assert "owner" in refused.json()["detail"]
    api.delete_document.assert_not_called()
    api.clear_data.assert_not_called()


def test_two_codes_with_the_same_name_have_separate_limits_but_one_code_is_one_allowance(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    body = {"session_id": "s", "query": "q"}
    first, second = code("alice", seconds=3600), code("alice", seconds=7200)
    assert first != second
    for _ in range(3):
        assert client.post("/chat", json=body, headers=header(first)).status_code == 200
    assert client.post("/chat", json=body, headers=header(first)).status_code == 429
    assert client.post("/chat", json=body, headers=header(second)).status_code == 200  # its own allowance

    monkeypatch.setattr(config, "GUEST_UPLOADS_PER_DAY", 1)
    add = {"json": {"urls": ["https://example.com"]}}
    assert client.post("/ingest", headers=header(first), **add).status_code == 200
    assert client.post("/ingest", headers=header(first), **add).status_code == 429
    assert client.post("/ingest", headers=header(second), **add).status_code == 200
    # a code passed on to someone else is still the same single allowance
    assert client.post("/ingest", headers=header(second), **add).status_code == 429


def test_a_guest_has_own_chat_limits_per_code_not_per_address(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    body = {"session_id": "s", "query": "q"}
    alice, bob = header(code("alice")), header(code("bob"))
    for _ in range(3):
        assert client.post("/chat/stream", json=body, headers=alice).status_code == 200
    slow = client.post("/chat", json=body, headers=alice)
    assert slow.status_code == 429
    assert "too quickly" in slow.json()["detail"]
    assert client.post("/chat", json=body, headers=bob).status_code == 200  # same address, other guest
    # alice's questions did not use up the anonymous visitors' allowance either
    assert client.post("/chat", json=body).status_code == 200


def test_a_guest_has_a_daily_chat_limit_with_its_own_message(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    clock = Clock()
    monkeypatch.setattr(
        security, "guest_chat_limiter",
        security.ChatLimiter(0, 2, 0, 0, clock=clock, day_message=security.GUEST_DAY_MESSAGE),
    )
    body = {"session_id": "s", "query": "q"}
    alice = header(code("alice"))
    assert client.post("/chat", json=body, headers=alice).status_code == 200
    assert client.post("/chat", json=body, headers=alice).status_code == 200
    capped = client.post("/chat", json=body, headers=alice)
    assert capped.status_code == 429
    assert "2 questions per day" in capped.json()["detail"]
    # the owner is never limited
    for _ in range(10):
        assert client.post("/chat", json=body, headers=header(KEY)).status_code == 200


def test_guest_chat_limits_can_be_switched_off(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    monkeypatch.setattr(security, "guest_chat_limiter", limiter(Clock()))
    for _ in range(20):
        assert client.post("/chat", json={"session_id": "s", "query": "q"}, headers=header(code())).status_code == 200


def test_a_guest_has_a_daily_cap_on_uploads_and_added_pages(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    monkeypatch.setattr(config, "GUEST_UPLOADS_PER_DAY", 2)
    add = {"json": {"urls": ["https://example.com"]}}
    alice, bob = header(code("alice")), header(code("bob"))
    assert client.post("/ingest", headers=alice, **add).status_code == 200
    assert client.post("/ingest", headers=alice, **add).status_code == 200
    capped = client.post("/ingest", headers=alice, **add)
    assert capped.status_code == 429
    assert "2 uploads" in capped.json()["detail"]
    assert client.post("/ingest", headers=bob, **add).status_code == 200  # the cap is per guest
    assert client.get("/upload/abc", headers=alice).status_code == 404  # checking progress is not counted
    # the owner is never capped
    for _ in range(5):
        assert client.post("/ingest", headers=header(KEY), **add).status_code == 200


def test_the_upload_cap_can_be_switched_off(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    monkeypatch.setattr(config, "GUEST_UPLOADS_PER_DAY", 0)
    for _ in range(8):
        assert client.post("/ingest", json={"urls": ["https://example.com"]}, headers=header(code())).status_code == 200


def test_an_expired_code_is_refused_with_a_clear_message_and_is_limited_like_a_visitor(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    expired = header(code(seconds=-5))
    refused = client.post("/ingest", json={"urls": ["https://example.com"]}, headers=expired)
    assert refused.status_code == 403
    assert "expired" in refused.json()["detail"]
    body = {"session_id": "s", "query": "q"}
    assert client.post("/chat", json=body, headers=expired).status_code == 200
    assert client.post("/chat", json=body, headers=expired).status_code == 200
    assert client.post("/chat", json=body, headers=expired).status_code == 429  # back to the visitor limit


def test_a_blocked_name_stops_working_at_once(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    alice = header(code("alice"))
    add = {"json": {"urls": ["https://example.com"]}}
    assert client.post("/ingest", headers=alice, **add).status_code == 200
    monkeypatch.setattr(config, "BLOCKED_GUESTS", {"alice"})
    refused = client.post("/ingest", headers=alice, **add)
    assert refused.status_code == 403
    assert "switched off" in refused.json()["detail"]
    assert client.post("/ingest", headers=header(code("bob")), **add).status_code == 200


def test_changing_the_owner_key_switches_off_every_guest_code(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    alice = header(code("alice"))
    add = {"json": {"urls": ["https://example.com"]}}
    assert client.post("/ingest", headers=alice, **add).status_code == 200
    monkeypatch.setattr(config, "ACCESS_KEY", "a-new-owner-key")
    assert client.post("/ingest", headers=alice, **add).status_code == 403


def test_forged_codes_count_as_wrong_attempts_but_expired_ones_do_not(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    monkeypatch.setattr(config, "AUTH_FAILURES_PER_10_MIN", 2)
    add = {"json": {"urls": ["https://example.com"]}}
    for _ in range(5):  # genuine but expired: nobody is guessing, so never blocked
        assert client.post("/ingest", headers=header(code(seconds=-5)), **add).status_code == 403
    forged = header("alice.4000000000.00000000000000000000000000000000")
    assert client.post("/ingest", headers=forged, **add).status_code == 403
    assert client.post("/ingest", headers=forged, **add).status_code == 403
    assert client.post("/ingest", headers=header(KEY), **add).status_code == 429


def test_auth_check_describes_a_guest(api, client, locked):
    made = code("alice", seconds=3600)
    body = client.get("/auth/check", headers=header(made)).json()
    assert (body["unlocked"], body["level"], body["name"]) == (True, "guest", "alice")
    assert body["expires_at"] == int(made.split(".")[1])

    body = client.get("/auth/check", headers=header(code(seconds=-5))).json()
    assert (body["unlocked"], body["level"], body["reason"]) == (False, "none", "expired")
    body = client.get("/auth/check", headers=header("nonsense")).json()
    assert (body["unlocked"], body["reason"]) == (False, "invalid")


def test_the_owner_key_still_does_everything(api, client, locked, monkeypatch):
    stub_chat(api, monkeypatch)
    owner = header(KEY)
    assert client.delete("/documents?source=x", headers=owner).status_code == 200
    assert client.post("/clear", headers=owner).status_code == 200


# ---------- startup check (APP_ENV) ----------

def test_development_starts_without_a_key(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "development")
    monkeypatch.setattr(config, "ACCESS_KEY", "")
    security.check_startup()  # no error: only a warning is logged


def test_production_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "ACCESS_KEY", "")
    with pytest.raises(RuntimeError, match="ACCESS_KEY is not set"):
        security.check_startup()


def test_production_refuses_a_short_key(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "ACCESS_KEY", "short-key")
    with pytest.raises(RuntimeError, match="too short"):
        security.check_startup()


def test_production_accepts_a_long_key(monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "ACCESS_KEY", KEY)
    security.check_startup()


@pytest.mark.parametrize("value", ["prod", "staging", "Production", ""])
def test_anything_but_development_counts_as_production(monkeypatch, value):
    # config lowercases and strips the value when it reads it; "" is what a missing/empty setting gives
    monkeypatch.setattr(config, "APP_ENV", value.strip().lower() or "production")
    monkeypatch.setattr(config, "ACCESS_KEY", "")
    with pytest.raises(RuntimeError):
        security.check_startup()


def test_the_default_when_app_env_is_not_set_is_production():
    # A fresh interpreter, with .env loading switched off and no APP_ENV in the environment.
    code = (
        "import sys, types; fake = types.ModuleType('dotenv'); fake.load_dotenv = lambda *a, **k: False; "
        "sys.modules['dotenv'] = fake; from app import config; print(config.APP_ENV)"
    )
    env = {k: v for k, v in os.environ.items() if k != "APP_ENV"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                            cwd=config.PROJECT_ROOT, check=True)
    assert result.stdout.strip() == "production"


def test_the_server_start_runs_the_check(api, monkeypatch):
    stub = MagicMock()
    monkeypatch.setattr(api, "check_startup", stub)
    with TestClient(api.app):
        pass
    stub.assert_called_once()


def test_the_server_does_not_start_in_production_without_a_key(api, monkeypatch):
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "ACCESS_KEY", "")
    with pytest.raises(RuntimeError, match="ACCESS_KEY"), TestClient(api.app):
        pass
