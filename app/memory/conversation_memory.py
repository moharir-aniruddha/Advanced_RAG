import threading
import time
from collections import OrderedDict

from app.config import SESSION_TTL_SECONDS, MAX_SESSIONS

MAX_MESSAGES_PER_SESSION = 10


class ConversationMemory:
    def __init__(self):
        # session_id -> {"messages": [...], "last_active": epoch_seconds}
        # OrderedDict so the front is always the least recently used session.
        self.sessions = OrderedDict()
        self._lock = threading.Lock()

    def get_history(self, session_id: str):
        with self._lock:
            session = self.sessions.get(session_id)
            if session is None:
                return ""

            # Format history as a string for the prompt
            history_str = ""
            for msg in session["messages"]:
                history_str += f"{msg['role']}: {msg['content']}\n"
            return history_str

    def add_message(self, session_id: str, role: str, content: str):
        with self._lock:
            now = time.time()

            if session_id not in self.sessions:
                self.sessions[session_id] = {"messages": [], "last_active": now}

            session = self.sessions[session_id]
            session["messages"].append({"role": role, "content": content})
            session["last_active"] = now

            # Keep only the last 10 messages to save context window space
            if len(session["messages"]) > MAX_MESSAGES_PER_SESSION:
                session["messages"] = session["messages"][-MAX_MESSAGES_PER_SESSION:]

            # Mark as most recently used.
            self.sessions.move_to_end(session_id)

            self._evict_expired(now)
            self._evict_lru_overflow()

    def clear_all(self):
        """Wipes conversation history for every session."""
        with self._lock:
            self.sessions = OrderedDict()

    def _evict_expired(self, now):
        """Drops sessions that have been idle longer than SESSION_TTL_SECONDS."""
        expired_ids = [
            sid for sid, session in self.sessions.items()
            if now - session["last_active"] > SESSION_TTL_SECONDS
        ]
        for sid in expired_ids:
            del self.sessions[sid]

    def _evict_lru_overflow(self):
        """Drops the least recently used sessions once over MAX_SESSIONS."""
        while len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)
