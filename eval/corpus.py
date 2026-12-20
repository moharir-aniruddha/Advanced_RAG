"""Page snapshots, and finding evidence strings inside them.

Every page is fetched once. Question evidence offsets and every eval ingest
use this saved text, so results don't move when a website changes."""
import hashlib
import json
import re

from app.ingestion.loader import WebDocumentLoader
from eval.configs import CACHE_DIR, PAGES

PAGE_DIR = CACHE_DIR / "pages"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_page(name: str) -> dict:
    """{"url", "text", "sha256"} for a page in PAGES, fetching it the first time."""
    path = PAGE_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    url = PAGES[name]
    docs, reason = WebDocumentLoader.load_url(url)
    if reason:
        raise RuntimeError(f"Could not load {url}: {reason}")
    page = {"url": url, "text": docs[0].page_content, "sha256": sha256(docs[0].page_content)}
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
    return page


def load_corpus() -> dict:
    return {name: load_page(name) for name in PAGES}


# Characters a model (or a web page) swaps freely for one another.
LOOKALIKES = ("-\u2010\u2011\u2012\u2013\u2014\u2212", "'\u2018\u2019", '"\u201c\u201d')


def _word_pattern(word: str) -> str:
    pattern = []
    for char in word:
        group = next((g for g in LOOKALIKES if char in g), None)
        pattern.append(f"[{re.escape(group)}]" if group else re.escape(char))
    return "".join(pattern)


def find_spans(evidence: str, text: str) -> list[tuple[int, int]]:
    """Every (start, end) where the evidence occurs. Any run of whitespace
    matches any other, since pages wrap lines in the middle of sentences, and
    so do the different kinds of hyphen and quote mark."""
    words = evidence.split()
    if not words:
        return []
    pattern = r"\s+".join(_word_pattern(word) for word in words)
    # The lookahead also counts overlapping occurrences.
    return [match.span(1) for match in re.finditer(f"(?=({pattern}))", text)]
