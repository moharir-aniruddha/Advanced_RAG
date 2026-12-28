"""Access control for the API: one shared access key and limits on chat.

- Protected actions (upload, add URL, delete, clear) need the header "X-Access-Key: <key>".
- Chat is open to everyone, but visitors WITHOUT the key are limited per visitor address and
  for the whole app, so strangers cannot use up the shared Groq quota.
- Visitors WITH the key are never limited.
- If no key is configured (ACCESS_KEY empty) everything is open. That is meant for local
  development only; a warning is logged at startup.

The counters live in memory: a restart or a redeploy resets them.
"""
import hmac
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from app import config
from app.observability.logger import logger

ACCESS_KEY_HEADER = "X-Access-Key"

MINUTE = 60
TEN_MINUTES = 600
DAY = 24 * 60 * 60

# When more addresses than this are being tracked, the ones with no recent activity are dropped.
MAX_TRACKED_ADDRESSES = 5000


class SlidingWindows:
    """Remembers when each key (for example a visitor address) did something, and counts how
    many of those events fall inside a time window. Thread-safe."""

    def __init__(self, keep_seconds, clock=time.time):
        self._keep = keep_seconds
        self._clock = clock
        self._events = {}
        self._lock = threading.Lock()

    def _recent(self, key, now):
        events = self._events.get(key)
        if events is None:
            return None
        while events and events[0] <= now - self._keep:
            events.popleft()
        return events

    def count(self, key, window):
        with self._lock:
            now = self._clock()
            events = self._recent(key, now)
            if not events:
                return 0
            return sum(1 for moment in reversed(events) if moment > now - window)

    def add(self, key):
        with self._lock:
            now = self._clock()
            if len(self._events) > MAX_TRACKED_ADDRESSES:
                for stale in [k for k in self._events if not self._recent(k, now)]:
                    del self._events[stale]
            self._events.setdefault(key, deque()).append(now)


class ChatLimiter:
    """Decides whether a visitor without the key may ask another question.
    A limit of 0 means "no limit" for that rule."""

    GLOBAL = "*"

    def __init__(self, ip_per_minute, ip_per_day, global_per_minute, global_per_day, clock=time.time):
        self.ip_per_minute = ip_per_minute
        self.ip_per_day = ip_per_day
        self.global_per_minute = global_per_minute
        self.global_per_day = global_per_day
        self._ips = SlidingWindows(DAY, clock)
        self._all = SlidingWindows(DAY, clock)
        self._lock = threading.Lock()

    def check(self, ip):
        """Returns None and counts the question if it is allowed, otherwise the message to show."""
        with self._lock:
            if self.ip_per_minute and self._ips.count(ip, MINUTE) >= self.ip_per_minute:
                return "You are asking too quickly. Please wait a few seconds and try again."
            if self.ip_per_day and self._ips.count(ip, DAY) >= self.ip_per_day:
                return (f"You have used today's {self.ip_per_day} free questions for this demo. "
                        "Ask the owner for an access key to ask more.")
            if self.global_per_minute and self._all.count(self.GLOBAL, MINUTE) >= self.global_per_minute:
                return "The demo is busy right now. Please try again in a minute."
            if self.global_per_day and self._all.count(self.GLOBAL, DAY) >= self.global_per_day:
                return "The demo has reached its daily question limit. Please try again tomorrow."
            # Only allowed questions are counted, so a refused request never uses up anyone's allowance.
            self._ips.add(ip)
            self._all.add(self.GLOBAL)
            return None


def _new_chat_limiter():
    return ChatLimiter(
        config.CHAT_LIMIT_IP_PER_MINUTE,
        config.CHAT_LIMIT_IP_PER_DAY,
        config.CHAT_LIMIT_GLOBAL_PER_MINUTE,
        config.CHAT_LIMIT_GLOBAL_PER_DAY,
    )


chat_limiter = _new_chat_limiter()
# Counts wrong-key attempts per visitor address, so the key cannot be guessed by trying many.
auth_failures = SlidingWindows(TEN_MINUTES)

if not config.ACCESS_KEY:
    logger.warning("ACCESS_KEY is not set: upload, delete and every other action are open to everyone.")


def client_ip(request: Request):
    """The visitor's address. Behind a hosting proxy the real address arrives in X-Forwarded-For;
    only the entries added by our own proxies are trusted (TRUSTED_PROXY_COUNT), because the
    visitor can write anything in the earlier ones."""
    trusted = config.TRUSTED_PROXY_COUNT
    forwarded = request.headers.get("x-forwarded-for", "")
    if trusted > 0 and forwarded:
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if hops:
            return hops[-trusted] if len(hops) >= trusted else hops[0]
    return request.client.host if request.client else "unknown"


def key_required():
    """True when an access key is configured."""
    return bool(config.ACCESS_KEY)


def key_is_valid(request: Request):
    """True if no key is configured (open mode) or the request carries the right key."""
    expected = config.ACCESS_KEY
    if not expected:
        return True
    given = request.headers.get(ACCESS_KEY_HEADER, "")
    # compare_digest takes the same time however many characters match, so timing does not leak the key
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def check_key(request: Request):
    """Like key_is_valid, but counts wrong attempts and blocks an address that tries too many."""
    ip = client_ip(request)
    limit = config.AUTH_FAILURES_PER_10_MIN
    if limit and auth_failures.count(ip, TEN_MINUTES) >= limit:
        raise HTTPException(status_code=429, detail="Too many wrong keys. Please wait a few minutes.")
    valid = key_is_valid(request)
    if not valid and request.headers.get(ACCESS_KEY_HEADER):
        auth_failures.add(ip)
    return valid


def require_access_key(request: Request):
    """Dependency for the protected actions."""
    if not check_key(request):
        raise HTTPException(status_code=403, detail="This action needs a valid access key.")


def limit_chat(request: Request):
    """Dependency for the chat endpoints."""
    if key_is_valid(request):
        return  # key holders (and open local development) are not limited
    message = chat_limiter.check(client_ip(request))
    if message:
        raise HTTPException(status_code=429, detail=message)
