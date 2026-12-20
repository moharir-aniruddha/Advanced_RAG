"""Compares refusal rules on the scores saved by the retrieval sweep.

Usage:
    python -m scripts.eval_thresholds
"""
import csv
import json

from app.config import MIN_RELEVANCE_SCORE
from eval import configs, gates


def main():
    saved = json.loads((configs.RESULTS_DIR / "retrieval.json").read_text(encoding="utf-8"))
    rows = saved["runs"]["production"]["rows"]

    def items(rule, keep=lambda r: True):
        return [(rule(r), r["category"] != "not_in_docs") for r in rows if keep(r)]

    table = []
    for threshold in [x / 2 for x in range(-4, 17)]:
        row = {"threshold": threshold, **gates.rates(items(gates.top_score), threshold)}
        for category in ("simple", "multi_part", "vague"):
            only = items(gates.top_score, lambda r: r["category"] == category)
            row[f"answered_{category}"] = gates.rates(only, threshold)["answer_rate"]
        table.append({k: round(v, 3) for k, v in row.items()})

    print(f"{'threshold':>9} {'answered':>9} {'refused':>8} {'vague':>6}")
    for row in table:
        print(f"{row['threshold']:9.1f} {row['answer_rate']:9.0%} {row['refusal_accuracy']:8.0%} "
              f"{row['answered_vague']:6.0%}")

    print(f"\nToday ({MIN_RELEVANCE_SCORE}):", gates.rates(items(gates.top_score), MIN_RELEVANCE_SCORE))
    for name, rule in (("top score", gates.top_score), ("above median", gates.above_median)):
        print(f"{name}: cross-validated {gates.cross_validate(items(rule))}; "
              f"fitted on all {gates.best_threshold(items(rule)):.2f}")

    negatives = sorted((r["top_score"], r["id"]) for r in rows if r["category"] == "not_in_docs")
    answerable = sorted((r["top_score"], r["id"]) for r in rows if r["category"] != "not_in_docs")
    print("\nHighest not-in-docs:", [(i, round(s, 2)) for s, i in negatives[-4:]])
    print("Lowest answerable:  ", [(i, round(s, 2)) for s, i in answerable[:6]])

    with open(configs.RESULTS_DIR / "thresholds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, table[0])
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
