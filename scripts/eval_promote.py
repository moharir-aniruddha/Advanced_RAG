"""Promotes reviewed draft entries into golden.json and holdout.json.

Only entries with "reviewed": true are promoted. A stratified sample (fixed seed,
same category proportions) goes to holdout.json, which is never used for tuning
and is only loaded with --final; the rest go to golden.json.
Refuses to run if the draft fails validation.
"""
import sys

from eval import dataset
from eval.pdf_text import load_frozen


def main():
    frozen = load_frozen()
    meta = dataset.load_json(dataset.META_PATH)
    entries = dataset.load_json(dataset.DRAFT_PATH)
    reviewed = [e for e in entries if e.get("reviewed")]
    print(f"{len(reviewed)} of {len(entries)} entries are reviewed")
    if not reviewed:
        print("Nothing to promote.")
        return 1
    problems = dataset.validate(reviewed, frozen.pages, meta=meta, frozen_hash=frozen.text_hash)
    if problems:
        print("Validation failed, nothing promoted:")
        for p in problems:
            print(f"  - {p}")
        return 1
    for entry in reviewed:
        dataset.compute_offsets(entry, frozen.pages)
    golden, holdout = dataset.split_holdout(reviewed)
    dataset.save_json(dataset.GOLDEN_PATH, golden)
    dataset.save_json(dataset.HOLDOUT_PATH, holdout)
    for name, rows in (("golden", golden), ("holdout", holdout)):
        counts = dataset.category_counts(rows)
        print(f"{name}: {len(rows)}  " + ", ".join(f"{c}={n}" for c, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
