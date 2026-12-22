"""Validates the PDF golden-dataset draft against the frozen PDF text (no LLM).

    python -m scripts.eval_validate_questions            # check only
    python -m scripts.eval_validate_questions --write    # also write evidence offsets

Checks: unique ids; every evidence string appears exactly once on its page
(offsets are computed from that match); the frozen-text hash matches the dataset
meta; every absent term is absent from the whole book (case-insensitive); and the
category rules in eval.dataset.validate.
"""
import argparse
import sys

from eval import dataset
from eval.pdf_text import load_frozen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", default=str(dataset.DRAFT_PATH), help="dataset file to validate")
    parser.add_argument("--write", action="store_true", help="write computed evidence offsets back to the file")
    args = parser.parse_args(argv)

    frozen = load_frozen()
    meta = dataset.load_json(dataset.META_PATH)
    entries = dataset.load_json(args.file)

    problems = dataset.validate(entries, frozen.pages, meta=meta, frozen_hash=frozen.text_hash)
    if args.write and not problems:
        for entry in entries:
            dataset.compute_offsets(entry, frozen.pages)
        dataset.save_json(args.file, entries)
        print(f"Wrote evidence offsets to {args.file}")

    counts = dataset.category_counts(entries)
    print(f"{len(entries)} questions: " + ", ".join(f"{c}={n}" for c, n in counts.items()))
    print(f"frozen text: {len(frozen.pages)} pages, hash {frozen.text_hash[:16]}...")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("OK: no problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
