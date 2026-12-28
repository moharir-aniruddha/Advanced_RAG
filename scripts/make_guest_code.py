"""Makes a guest code: a time-limited access code you can send to one person.

    python -m scripts.make_guest_code alice 7      # a code for "alice" that works for 7 days

A guest can chat, upload PDFs and add web pages (a few per day), but cannot delete anything.
The code is signed with ACCESS_KEY, so it must be made with the SAME key the server uses. To make
a code for a deployed server, set that key just for this command, for example (PowerShell):

    $env:ACCESS_KEY = "<the key set on the server>"; python -m scripts.make_guest_code alice 7

To switch a code off before it expires, add its name to BLOCKED_GUESTS on the server.
Changing ACCESS_KEY on the server switches off every guest code at once.
"""
import sys
import time
from datetime import UTC, datetime

from api.security import GUEST_NAME_PATTERN, make_guest_code
from app import config

DAY = 24 * 60 * 60
MAX_DAYS = 90


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    name, days_text = argv
    if not GUEST_NAME_PATTERN.match(name.strip().lower()):
        print("The name may only use letters, digits, '-' and '_' (at most 32 characters).")
        return 2
    try:
        days = float(days_text)
    except ValueError:
        days = 0
    if not 0 < days <= MAX_DAYS:
        print(f"Days must be a number between 0 and {MAX_DAYS}.")
        return 2
    if not config.ACCESS_KEY:
        print("ACCESS_KEY is not set, so there is nothing to sign the code with.")
        return 1

    expires_at = int(time.time() + days * DAY)
    code = make_guest_code(name, expires_at, config.ACCESS_KEY)
    until = datetime.fromtimestamp(expires_at, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    print(f"Guest code for {name.strip().lower()} (works until {until}):\n")
    print(code)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
