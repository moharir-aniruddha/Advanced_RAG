"""Retrieval sweep on the tuning questions: change one thing, carry the winner.

Usage:
    python -m scripts.eval_retrieval
    python -m scripts.eval_retrieval --limit 2   # quick check
"""
import argparse
import csv
import json
import time

from transformers import AutoTokenizer

from app.config import EMBEDDING_MODEL, RERANKER_MODEL
from app.reranking.reranker import Reranker
from app.vectordb.vector_store import VectorStoreManager
from eval import configs, pipeline
from eval.metrics import bootstrap_interval, mean, merge, score_question

ANSWERABLE = ("simple", "multi_part", "vague")


class Sweep:
    def __init__(self, questions, rewrites):
        self.questions = questions
        self.rewrites = rewrites
        self.reranker = Reranker()
        self.reranker.model = self.scores = pipeline.CachedScores(self.reranker.model)
        self.indexes = {}
        self.runs = {}
        self.tokenizers = [AutoTokenizer.from_pretrained(m) for m in (EMBEDDING_MODEL, RERANKER_MODEL)]
        base = self.index(configs.BASELINE)
        self.budget = configs.BASELINE_TOP_K * base.mean_length

    def index(self, config):
        name = pipeline.collection_name(config)
        if name not in self.indexes:
            print(f"  ingesting {name}", flush=True)
            self.indexes[name] = pipeline.Index(config)
        return self.indexes[name]

    def truncated(self, index):
        """Share of chunks cut off by the 512-token limit of each model."""
        texts = [c.page_content for c in index.chunks.values()]
        question = max((q["question"] for q in self.questions), key=len)
        embed, rerank = self.tokenizers
        return (mean(len(i) > 512 for i in embed(texts)["input_ids"]),
                mean(len(i) > 512 for i in rerank([question] * len(texts), texts)["input_ids"]))

    def run(self, label, config, budget=None, pool=None, top_k=None):
        budget = budget or self.budget
        if label in self.runs:
            return self.runs[label]
        start = time.time()
        index = self.index(config)
        top_k = top_k or max(1, round(budget / index.mean_length))
        pool = pool or configs.POOL_FACTOR * top_k
        rows = []
        for q in self.questions:
            self.scores.spent_ms = 0.0
            result = pipeline.retrieve(index, config, q["question"], self.rewrites, self.reranker, max(pool, 10))
            docs = [d for d, _ in result["docs"]]
            if config["neighbours"]:
                groups = pipeline.neighbour_groups(index, docs, budget)
            else:
                groups = [[pipeline.span(d)] for d in docs[:top_k]]
            chars = sum(e - s for _, s, e in merge([s for g in groups for s in g]))
            row = {"id": q["id"], "category": q["category"], "chars": chars, "retrieve_ms": result["timings"]["retrieve_ms"],
                   "rerank_ms": round(self.scores.spent_ms, 2) if config["reranker"] else 0.0,
                   "top_score": float(result["docs"][0][1]) if config["reranker"] and docs else None,
                   "scores": [float(s) for _, s in result["docs"][:10]]}
            if q["category"] in ANSWERABLE:
                evidence = [(e["source"], e["start"], e["end"]) for e in q["evidence"]]
                row.update(score_question(evidence, groups))
                for k in (5, 10):
                    plain = [[pipeline.span(d)] for d in docs[:k]]
                    row[f"recall@{k}"] = score_question(evidence, plain)["recall"]
            rows.append(row)
        self.scores.save()
        embed_cut, rerank_cut = self.truncated(index)
        self.runs[label] = {
            "label": label, "config": config, "budget": round(budget), "top_k": top_k, "pool": pool,
            "chunks": len(index.chunks), "embed_truncated": embed_cut, "rerank_truncated": rerank_cut,
            "rows": rows,
        }
        print(f"{label:28} recall {self.metric(label, 'recall'):.3f}  top_k {top_k:2}  "
              f"({time.time() - start:.0f}s)", flush=True)
        return self.runs[label]

    def metric(self, label, name, category=None):
        return mean(r[name] for r in self.runs[label]["rows"]
                    if name in r and (category is None or r["category"] == category))

    def difference(self, best, other):
        """(low, high) of best minus other, per question."""
        a, b = ([r["recall"] for r in self.runs[x]["rows"] if "recall" in r] for x in (best, other))
        return bootstrap_interval([x - y for x, y in zip(a, b)])

    def choose(self, step, labels):
        """`labels` in order of preference (current or simplest first). Picks the
        first one that is within noise of the best."""
        best = max(labels, key=lambda name: self.metric(name, "recall"))
        for label in labels:
            if self.difference(best, label)[0] <= 0:
                print(f"  step {step}: best mean {best}; chosen {label}\n", flush=True)
                self.choices.append({"step": step, "best_mean": best, "chosen": label})
                return label

    def sweep(self):
        self.choices = []
        base = dict(configs.BASELINE)
        self.run("production", base, pool=20, top_k=configs.BASELINE_TOP_K)

        def sized(size, fraction=0.2, **changes):
            return {**base, "size": size, "overlap": int(size * fraction), **changes}

        sizes = {s: f"size {s}" for s in configs.SIZES}
        for size, label in sizes.items():
            self.run(label, sized(size))
        order = sorted(configs.SIZES, key=lambda s: (s != base["size"], s))
        chosen = self.choose("A chunk size", [sizes[s] for s in order])
        for size in configs.SIZES:
            self.run(f"size {size} @8000", sized(size), budget=8000)
        size = self.runs[chosen]["config"]["size"]

        labels = [chosen]
        for fraction in (0.15, 0.10):
            label = f"size {size} overlap {fraction:.0%}"
            self.run(label, sized(size, fraction))
            labels.append(label)
        chosen = self.choose("B overlap", labels)
        winner = self.runs[chosen]["config"]

        second = 300 if size != 300 else 800
        self.run(f"size {second} no header", sized(second, header=False))
        self.run(f"size {size} no header", {**winner, "header": False})
        chosen = self.choose("C header", [chosen, f"size {size} no header"])
        winner = self.runs[chosen]["config"]

        singles = {"dense only": {"mode": "dense"}, "bm25 only": {"mode": "bm25"},
                   "no reranker": {"reranker": False}, "no rewriter": {"rewriter": False}}
        for label, change in singles.items():
            self.run(label, {**winner, **change})
        # The gate needs reranker scores, so "no reranker" is reported but not eligible.
        mode = self.choose("D search mode", [chosen, "dense only", "bm25 only"])
        rewrite = self.choose("D rewriter", [chosen, "no rewriter"])
        winner = {**winner, "mode": self.runs[mode]["config"]["mode"],
                  "rewriter": self.runs[rewrite]["config"]["rewriter"]}
        self.run("combined", winner)

        for n in sorted({300, 500, winner["size"]}):
            config = sized(n) if n != winner["size"] else winner
            self.run(f"size {n} + neighbours", {**config, "neighbours": True})
        self.choose("E neighbours", ["combined", f"size {winner['size']} + neighbours"])


COLUMNS = ["label", "n", "recall", "simple", "multi_part", "vague", "all_found(multi)", "recall@5",
           "recall@10", "hit", "mrr", "coverage", "source_recall", "top_k", "pool", "chars", "chunks",
           "embed_truncated", "rerank_truncated", "retrieve_ms", "rerank_ms", "diff_from_production"]


def summarise(sweep):
    table = []
    for label, run in sweep.runs.items():
        row = {"label": label, "n": sum("recall" in r for r in run["rows"])}
        for name in ("recall", "recall@5", "recall@10", "hit", "mrr", "coverage", "source_recall",
                     "chars", "retrieve_ms", "rerank_ms"):
            row[name] = round(sweep.metric(label, name), 3)
        for category in ANSWERABLE:
            row[category] = round(sweep.metric(label, "recall", category), 3)
        row["all_found(multi)"] = round(sweep.metric(label, "all_found", "multi_part"), 3)
        for name in ("top_k", "pool", "chunks", "embed_truncated", "rerank_truncated"):
            row[name] = round(run[name], 3)
        low, high = sweep.difference(label, "production")
        row["diff_from_production"] = f"{low:+.3f} to {high:+.3f}"
        table.append(row)
    return table


def main():
    parser = argparse.ArgumentParser(description="Retrieval sweep on the tuning questions.")
    parser.add_argument("--limit", type=int, help="Use only the first N questions, save nothing.")
    args = parser.parse_args()

    questions = json.loads(configs.QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = [q for q in questions if q["category"] != "injection"][: args.limit]
    pipeline.use_local_qdrant()
    print("Rewrites (cached after the first run)", flush=True)
    rewrites = pipeline.frozen_rewrites([q["question"] for q in questions])
    sweep = Sweep(questions, rewrites)
    sweep.sweep()
    VectorStoreManager.client().close()
    if args.limit:
        return

    configs.RESULTS_DIR.mkdir(exist_ok=True)
    table = summarise(sweep)
    with open(configs.RESULTS_DIR / "retrieval.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    (configs.RESULTS_DIR / "retrieval.json").write_text(json.dumps(
        {"note": "Tuning questions; configs selected on the same questions.",
         "choices": sweep.choices, "runs": sweep.runs}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
