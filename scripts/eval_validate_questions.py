"""Checks the reviewed draft, and writes the tuning and hold-out question files.

Usage:
    python -m scripts.eval_validate_questions             # report only
    python -m scripts.eval_validate_questions --promote   # write both files
"""
import argparse
import json
from collections import Counter

from eval.configs import DRAFT_PATH, HOLDOUT_PATH, QUESTION_COUNTS, QUESTIONS_PATH
from eval.corpus import load_corpus
from eval.questions import check_entry, split_holdout


def main():
    parser = argparse.ArgumentParser(description="Validate the reviewed eval questions.")
    parser.add_argument("--promote", action="store_true", help="Write the question files.")
    parser.add_argument("--force", action="store_true", help="Replace an existing hold-out.")
    args = parser.parse_args()

    corpus = load_corpus()
    pages = {page["url"]: page["text"] for page in corpus.values()}
    hashes = {page["url"]: page["sha256"] for page in corpus.values()}

    usable = []
    for entry in json.loads(DRAFT_PATH.read_text(encoding="utf-8")):
        if not entry.get("reviewed"):
            continue
        problems, evidence = check_entry(entry, pages)
        if problems:
            print(f"{entry['id']}: " + "; ".join(problems))
            continue
        usable.append({
            "id": entry["id"], "category": entry["category"], "question": entry["question"],
            "expected_sources": sorted({e["source"] for e in evidence}),
            "evidence": [{**e, "page_sha256": hashes[e["source"]]} for e in evidence],
            "reference_answer": entry.get("reference_answer") or None,
            "must_not_contain": entry.get("must_not_contain", []),
        })

    counts = Counter(e["category"] for e in usable)
    print("\nReviewed and valid (need):")
    for category, sizes in QUESTION_COUNTS.items():
        print(f"  {category:12} {counts[category]:3} ({sum(sizes)})")

    if not args.promote:
        return
    if HOLDOUT_PATH.exists() and not args.force:
        raise SystemExit("The hold-out already exists and is locked. --force replaces it.")
    tuning, holdout = split_holdout(usable)
    for path, entries in ((QUESTIONS_PATH, tuning), (HOLDOUT_PATH, holdout)):
        path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(entries)} questions to {path}")


if __name__ == "__main__":
    main()
