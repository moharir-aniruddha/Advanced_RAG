"""Writes eval/datasets/pdf/review.md from draft.json (question, ground truth, evidence quotes with pages)."""
from eval import dataset


def main():
    entries = dataset.load_json(dataset.DRAFT_PATH)
    meta = dataset.load_json(dataset.META_PATH)
    dataset.REVIEW_PATH.write_text(dataset.render_review(entries, meta), encoding="utf-8")
    print(f"Wrote {dataset.REVIEW_PATH} ({len(entries)} questions)")


if __name__ == "__main__":
    main()
