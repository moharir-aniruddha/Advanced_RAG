"""Access control for the API: an owner key, expiring guest codes, and limits on chat.

Everybody sends the header "X-Access-Key: <something>". What that is decides the level:
- the OWNER key (ACCESS_KEY): may do everything (upload, add a web page, delete, clear) and is never limited;
- a GUEST code ("name.expiry.signature", made with scripts/make_guest_code.py and signed with the
  owner key): may chat (own limits per code), upload and add web pages (a few per day), but not
  delete or clear. It stops
  working at its expiry date, or at once if the name is listed in BLOCKED_GUESTS;
- nothing / a wrong key: may only chat, limited per visitor address and for the whole app, so
  strangers cannot use up the shared Groq quota.
- If no key is configured (ACCESS_KEY empty) everybody is the owner. That is meant for local
  development only; a warning is logged at startup.

Guest codes need no database: the server recomputes the signature from the name, the date and the
owner key. Changing the owner key invalidates every guest code.
The counters live in memory: a restart or a redeploy resets them.
"""
import hashlib
import hmac
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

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

    DAY_MESSAGE = ("You have used today's {limit} free questions for this demo. "
                   "Ask the owner for an access key to ask more.")

    def __init__(self, ip_per_minute, ip_per_day, global_per_minute, global_per_day, clock=time.time,
                 day_message=DAY_MESSAGE):
        self.day_message = day_message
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
                return self.day_message.format(limit=self.ip_per_day)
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


GUEST_DAY_MESSAGE = "Your guest code allows {limit} questions per day. Please try again tomorrow."

chat_limiter = _new_chat_limiter()
# Chat limits for each guest code (counted by the whole code, so two codes never share a limit,
# and not by address).
guest_chat_limiter = ChatLimiter(
    config.GUEST_CHAT_PER_MINUTE,
    config.GUEST_CHAT_PER_DAY,
    0,
    0,
    day_message=GUEST_DAY_MESSAGE,
)
# Counts wrong-key attempts per visitor address, so the key cannot be guessed by trying many.
auth_failures = SlidingWindows(TEN_MINUTES)
# Counts the uploads and added web pages of each guest code.
guest_uploads = SlidingWindows(DAY)

def check_startup():
    """Run when the server starts. In development an empty ACCESS_KEY is allowed (everything open) and
    only logged. In production the server refuses to start without a proper key, so a mistake in the
    hosting settings cannot leave the app open to everyone."""
    key = config.ACCESS_KEY
    if config.APP_ENV == "development":
        if not key:
            logger.warning("ACCESS_KEY is not set: upload, delete and every other action are open to everyone.")
        return
    if not key:
        raise RuntimeError(
            "ACCESS_KEY is not set. The server will not start in production without it, because "
            "everyone could upload and delete documents. Set ACCESS_KEY in the server's settings, "
            "or set APP_ENV=development on your own computer."
        )
    if len(key) < config.MIN_ACCESS_KEY_LENGTH:
        raise RuntimeError(
            f"ACCESS_KEY is too short (at least {config.MIN_ACCESS_KEY_LENGTH} characters are needed in "
            "production). Use a long random phrase."
        )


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


# ---------- who is asking: owner, guest or nobody ----------

OWNER = "owner"
GUEST = "guest"
NOBODY = "none"

GUEST_NAME_PATTERN = re.compile(r"^[a-z0-9_-]{1,32}$")
SIGNATURE_LENGTH = 32  # hex characters kept from the HMAC (128 bits)


@dataclass(frozen=True)
class Access:
    """What the key in a request allows. `reason` explains a refusal: "invalid", "expired" or "blocked"."""
    level: str
    name: str = ""
    expires_at: int = 0
    reason: str = ""
    code: str = ""  # the whole guest code; it is what a guest's limits are counted by


def _sign(key, name, expires_at):
    # The "guest." prefix keeps this signature from ever being valid for any other purpose.
    message = f"guest.{name}.{expires_at}".encode()
    return hmac.new(key.encode("utf-8"), message, hashlib.sha256).hexdigest()[:SIGNATURE_LENGTH]


def make_guest_code(name, expires_at, key):
    """A guest code: "<name>.<expiry as unix seconds>.<signature>". Only someone who knows the
    key can make a valid one, and the name or the date cannot be changed without breaking it."""
    name = name.strip().lower()
    if not GUEST_NAME_PATTERN.match(name):
        raise ValueError("A guest name may only use letters, digits, '-' and '_' (at most 32 characters).")
    if not key:
        raise ValueError("No access key is set, so guest codes cannot be made.")
    expires_at = int(expires_at)
    return f"{name}.{expires_at}.{_sign(key, name, expires_at)}"


def read_guest_code(code, key, now=None):
    """Checks a guest code against the key: signature first, then blocked names, then the date."""
    parts = code.split(".")
    if len(parts) != 3:
        return Access(NOBODY, reason="invalid")
    name, expiry_text, signature = parts
    if not GUEST_NAME_PATTERN.match(name) or not expiry_text.isdigit() or len(expiry_text) > 12:
        return Access(NOBODY, reason="invalid")
    expires_at = int(expiry_text)
    if not hmac.compare_digest(signature.encode("utf-8"), _sign(key, name, expires_at).encode("utf-8")):
        return Access(NOBODY, reason="invalid")
    # From here on the code is genuine, so the reasons below are safe to tell the visitor.
    if name in config.BLOCKED_GUESTS:
        return Access(NOBODY, name=name, expires_at=expires_at, reason="blocked")
    if expires_at <= (time.time() if now is None else now):
        return Access(NOBODY, name=name, expires_at=expires_at, reason="expired")
    return Access(GUEST, name=name, expires_at=expires_at, code=code)


def identify(request: Request, now=None):
    """Who is asking. With no key configured (local development) everybody is the owner."""
    expected = config.ACCESS_KEY
    if not expected:
        return Access(OWNER)
    given = request.headers.get(ACCESS_KEY_HEADER, "")
    if not given:
        return Access(NOBODY)
    # compare_digest takes the same time however many characters match, so timing does not leak the key
    if hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8")):
        return Access(OWNER)
    return read_guest_code(given, expected, now)


def check_access(request: Request):
    """Like identify, but counts wrong attempts and blocks an address that tries too many."""
    ip = client_ip(request)
    limit = config.AUTH_FAILURES_PER_10_MIN
    if limit and auth_failures.count(ip, TEN_MINUTES) >= limit:
        raise HTTPException(status_code=429, detail="Too many wrong keys. Please wait a few minutes.")
    access = identify(request)
    if access.level == NOBODY and access.reason == "invalid":
        auth_failures.add(ip)
    return access


REFUSALS = {
    "expired": "This access code has expired. Ask the owner for a new one.",
    "blocked": "This access code has been switched off by the owner.",
}


def _refuse(access, default):
    raise HTTPException(status_code=403, detail=REFUSALS.get(access.reason, default))


def require_access_key(request: Request):
    """Dependency for actions the owner and guests may do (upload, add a web page)."""
    access = check_access(request)
    if access.level == NOBODY:
        _refuse(access, "This action needs a valid access key.")


def require_owner(request: Request):
    """Dependency for actions only the owner may do (delete, clear)."""
    access = check_access(request)
    if access.level == NOBODY:
        _refuse(access, "This action needs a valid access key.")
    if access.level != OWNER:
        raise HTTPException(status_code=403, detail="Only the owner can do this.")


def limit_guest_uploads(request: Request):
    """Dependency for upload and add-a-web-page: a guest may do this a few times a day."""
    access = identify(request)
    limit = config.GUEST_UPLOADS_PER_DAY
    if access.level != GUEST or not limit:
        return
    if guest_uploads.count(access.code, DAY) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Your guest code allows {limit} uploads or added pages per day. Please try again tomorrow.",
        )
    guest_uploads.add(access.code)


def limit_chat(request: Request):
    """Dependency for the chat endpoints: the owner (and open local development) is not limited,
    a guest has its own limits, everybody else the visitor limits."""
    access = identify(request)
    if access.level == OWNER:
        return
    if access.level == GUEST:
        message = guest_chat_limiter.check(access.code)
    else:
        message = chat_limiter.check(client_ip(request))
    if message:
        raise HTTPException(status_code=429, detail=message)
