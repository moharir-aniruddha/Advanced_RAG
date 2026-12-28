"""Access key and chat limits. Fakes only: no models, no network."""
import importlib
import sys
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
    assert client.get("/auth/check").json() == {"key_required": True, "unlocked": False}
    assert client.get("/auth/check", headers={"X-Access-Key": KEY}).json() == {"key_required": True, "unlocked": True}
    assert client.get("/auth/check", headers={"X-Access-Key": "x"}).json() == {"key_required": True, "unlocked": False}


def test_auth_check_when_no_key_is_configured(client):
    assert client.get("/auth/check").json() == {"key_required": False, "unlocked": True}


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
