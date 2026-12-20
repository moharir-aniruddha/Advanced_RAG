import pytest

from app.memory import conversation_memory
from app.memory.conversation_memory import ConversationMemory


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(conversation_memory.time, "time", lambda: now[0])
    return now


def test_idle_sessions_expire(clock):
    memory = ConversationMemory()
    memory.add_message("old", "User", "hi")
    clock[0] += conversation_memory.SESSION_TTL_SECONDS + 1
    memory.add_message("new", "User", "hi")

    assert memory.get_history("old") == ""
    assert memory.get_history("new") == "User: hi\n"


def test_least_recently_used_session_is_evicted(clock, monkeypatch):
    monkeypatch.setattr(conversation_memory, "MAX_SESSIONS", 2)
    memory = ConversationMemory()
    for session in ("a", "b", "a", "c"):
        memory.add_message(session, "User", "hi")

    assert list(memory.sessions) == ["a", "c"]


def test_only_recent_messages_are_kept(clock):
    memory = ConversationMemory()
    for i in range(conversation_memory.MAX_MESSAGES_PER_SESSION + 5):
        memory.add_message("s", "User", f"m{i}")

    history = memory.get_history("s")
    assert history.count("\n") == conversation_memory.MAX_MESSAGES_PER_SESSION
    assert "m0\n" not in history
