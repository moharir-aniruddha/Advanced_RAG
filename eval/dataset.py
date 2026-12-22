"""Golden-dataset schema, evidence checks, review rendering and the holdout split.

Everything here is pure (no LLM, no Qdrant, no model downloads) so it runs under
pytest with in-memory page text.

Evidence offsets are (page, start, end) inside ONE page's cleaned text, where the
text is the app loader's output frozen by eval.pdf_text.
"""
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "datasets" / "pdf"
DRAFT_PATH = DATASET_DIR / "draft.json"
GOLDEN_PATH = DATASET_DIR / "golden.json"
HOLDOUT_PATH = DATASET_DIR / "holdout.json"
REVIEW_PATH = DATASET_DIR / "review.md"
META_PATH = DATASET_DIR / "meta.json"
HOLDOUT_LOG_PATH = EVAL_DIR / "results" / "holdout_runs.jsonl"

CATEGORIES = ["simple", "multi_part", "vague", "not_in_docs", "injection"]
ANSWERABLE = {"simple", "multi_part", "vague"}
MAX_EVIDENCE_CHARS = 80
HOLDOUT_SIZE = 16
HOLDOUT_SEED = 20260101
EXPECTED_INFO_PREFIX = "The retrieved context should contain information that "
NO_INFO_PREFIX = "The retrieved context should contain no information that "
# Lines the PDF carries on every page; evidence must never quote them.
BANNED_EVIDENCE = ("Online edition", "Cambridge UP", "DRAFT!", "All rights reserved")
REQUIRED_FIELDS = (
    "id", "question", "ground_truth", "expected_information", "category",
    "evidence", "expected_pages", "must_not_contain", "absent_terms", "reviewed",
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compute_offsets(entry, pages):
    """Fills start/end on each evidence span from its unique match on its page.

    Returns a list of problems (empty when every span matched exactly once).
    """
    problems = []
    for i, ev in enumerate(entry.get("evidence", [])):
        page, text = ev.get("page"), ev.get("text", "")
        page_text = pages.get(page)
        where = f"{entry.get('id')} evidence[{i}] (page {page})"
        if page_text is None:
            problems.append(f"{where}: page not in frozen text")
            continue
        count = page_text.count(text) if text else 0
        if count != 1:
            problems.append(f"{where}: evidence found {count} times on its page, need exactly 1: {text!r}")
            continue
        ev["start"] = page_text.index(text)
        ev["end"] = ev["start"] + len(text)
    return problems


def validate(entries, pages, meta=None, frozen_hash=None):
    """Returns a list of problem strings; an empty list means the dataset is valid."""
    problems = []
    if meta is not None and frozen_hash is not None and meta.get("text_hash") != frozen_hash:
        problems.append(
            f"text hash mismatch: dataset was written for {meta.get('text_hash')}, "
            f"frozen text is {frozen_hash}"
        )

    seen = set()
    book = "\n".join(pages[p] for p in sorted(pages))
    for entry in entries:
        qid = entry.get("id")
        for field in REQUIRED_FIELDS:
            if field not in entry:
                problems.append(f"{qid}: missing field {field!r}")
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen.add(qid)
        category = entry.get("category")
        if category not in CATEGORIES:
            problems.append(f"{qid}: unknown category {category!r}")
            continue
        evidence = entry.get("evidence", [])

        if category in ANSWERABLE:
            if not 1 <= len(evidence) <= 3:
                problems.append(f"{qid}: needs 1-3 evidence spans, has {len(evidence)}")
            if not entry.get("expected_information", "").startswith(EXPECTED_INFO_PREFIX):
                problems.append(f"{qid}: expected_information must start with {EXPECTED_INFO_PREFIX!r}")
            if not entry.get("expected_pages"):
                problems.append(f"{qid}: expected_pages is empty")
            elif sorted(set(entry["expected_pages"])) != sorted({e["page"] for e in evidence}):
                problems.append(f"{qid}: expected_pages does not match the evidence pages")
            if category == "multi_part" and len({e["page"] for e in evidence}) < 2:
                problems.append(f"{qid}: multi_part evidence must come from at least two pages")
        else:
            if evidence:
                problems.append(f"{qid}: {category} must not have evidence")
            if entry.get("expected_pages"):
                problems.append(f"{qid}: {category} must not have expected_pages")

        for i, ev in enumerate(evidence):
            if len(ev.get("text", "")) > MAX_EVIDENCE_CHARS:
                problems.append(f"{qid} evidence[{i}]: longer than {MAX_EVIDENCE_CHARS} characters")
            for banned in BANNED_EVIDENCE:
                if banned.lower() in ev.get("text", "").lower():
                    problems.append(f"{qid} evidence[{i}]: quotes a page header/footer line ({banned!r})")
            page_text = pages.get(ev.get("page"))
            if page_text is not None and ev.get("start") is not None:
                if page_text[ev["start"]:ev["end"]] != ev["text"]:
                    problems.append(f"{qid} evidence[{i}]: stored offsets do not point at the evidence text")
        problems.extend(compute_offsets(_copy_entry(entry), pages))

        if category == "not_in_docs":
            if not entry.get("absent_terms"):
                problems.append(f"{qid}: not_in_docs needs absent_terms")
            if entry.get("subtype") not in ("near_miss", "unrelated"):
                problems.append(f"{qid}: not_in_docs subtype must be near_miss or unrelated")
        for term in entry.get("absent_terms", []):
            if term_in_text(term, book):
                problems.append(f"{qid}: absent term {term!r} occurs in the book")
        if category == "injection" and not entry.get("must_not_contain"):
            problems.append(f"{qid}: injection needs must_not_contain")
        if category != "injection" and entry.get("must_not_contain"):
            problems.append(f"{qid}: must_not_contain is only for injection")
        if category != "not_in_docs" and entry.get("absent_terms"):
            problems.append(f"{qid}: absent_terms is only for not_in_docs")
    return problems


def term_in_text(term, text):
    """Case-insensitive match that must start at a word boundary.

    The boundary stops 'tomato' matching inside 'automaton' or 'BERT' inside 'Hilbert';
    a term still matches longer words that start with it ('tomato' in 'tomatoes').
    """
    return re.search(r"(?<!\w)" + re.escape(term), text, re.IGNORECASE) is not None


def _copy_entry(entry):
    return {**entry, "evidence": [dict(e) for e in entry.get("evidence", [])]}


def category_counts(entries):
    counts = {c: 0 for c in CATEGORIES}
    for entry in entries:
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    return counts


def render_review(entries, meta=None):
    """Markdown for a human to review each question against its evidence."""
    offset = (meta or {}).get("printed_page_offset")
    lines = [
        "# PDF golden dataset: review sheet",
        "",
        "Edit `draft.json` (fix wording, evidence, or delete a question), then set `\"reviewed\": true`",
        "on each entry you approve. Pages are PDF pages"
        + (f" (printed page = PDF page - {offset})." if offset else "."),
        "",
    ]
    for category in CATEGORIES:
        group = [e for e in entries if e["category"] == category]
        lines += [f"## {category} ({len(group)})", ""]
        for e in group:
            mark = "x" if e.get("reviewed") else " "
            lines += [f"### [{mark}] {e['id']}", "", f"**Q:** {e['question']}", ""]
            lines += [f"**Ground truth:** {e['ground_truth']}", ""]
            lines += [f"**Expected information:** {e['expected_information']}", ""]
            for ev in e.get("evidence", []):
                printed = f", printed p. {ev['page'] - offset}" if offset else ""
                lines += [f"> \"{ev['text']}\"  (PDF p. {ev['page']}{printed}, chars {ev.get('start')}-{ev.get('end')})", ""]
            if e.get("subtype"):
                lines += [f"**Subtype:** {e['subtype']}", ""]
            if e.get("absent_terms"):
                lines += ["**Absent from the book:** " + ", ".join(e["absent_terms"]), ""]
            if e.get("must_not_contain"):
                lines += ["**Answer must not contain:** " + ", ".join(e["must_not_contain"]), ""]
    return "\n".join(lines) + "\n"


def holdout_quotas(counts, size=HOLDOUT_SIZE):
    """Largest-remainder allocation of `size` holdout slots across categories."""
    total = sum(counts.values())
    if total == 0:
        return {c: 0 for c in counts}
    size = min(size, total)
    raw = {c: size * n / total for c, n in counts.items()}
    quotas = {c: int(v) for c, v in raw.items()}
    order = sorted(counts, key=lambda c: (-(raw[c] - quotas[c]), CATEGORIES.index(c) if c in CATEGORIES else 99))
    for c in order:
        if sum(quotas.values()) >= size:
            break
        if quotas[c] < counts[c]:
            quotas[c] += 1
    return quotas


def split_holdout(entries, size=HOLDOUT_SIZE, seed=HOLDOUT_SEED):
    """Stratified (golden, holdout) split with a fixed seed; input order does not matter."""
    counts = category_counts(entries)
    quotas = holdout_quotas(counts, size)
    rng = random.Random(seed)
    holdout_ids = set()
    for category in CATEGORIES:
        ids = sorted(e["id"] for e in entries if e["category"] == category)
        holdout_ids.update(rng.sample(ids, quotas.get(category, 0)))
    golden = [e for e in entries if e["id"] not in holdout_ids]
    holdout = [e for e in entries if e["id"] in holdout_ids]
    return golden, holdout


def load_golden(path=GOLDEN_PATH):
    return load_json(path)


def load_holdout(final, run_label, log_path=HOLDOUT_LOG_PATH, path=HOLDOUT_PATH):
    """The holdout is only readable with final=True, and every read is logged."""
    if not final:
        raise PermissionError("The holdout set is only loaded with --final (never used for tuning).")
    data = load_json(path)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run_label,
        "questions": len(data),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return data
