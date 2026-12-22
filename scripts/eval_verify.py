"""Checks the harness against the app: same top chunks as a direct RetrievalAgent call, and a stable second run.

    python -m scripts.eval_verify retrieval     # 3 questions: harness retrieval vs a freshly built RetrievalAgent
    python -m scripts.eval_verify compare A B   # two run folders: identical quality numbers?

The retrieval check uses the cached query rewrites (a missing one costs one rewriter call and is then cached).
"""
import json
import sys

from eval import budget
from eval.session import RESULTS_DIR, open_session


def chunk_ids(retrieval):
    return [(d.metadata.get("source"), d.metadata.get("chunk_index"), round(float(score), 5))
            for d, score in retrieval["docs"]]


def check_retrieval():
    s = open_session()
    from app.agents.retrieval_agent import RetrievalAgent
    from app.reranking.reranker import Reranker
    from app.retrieval.hybrid_retriever import HybridRetriever
    from app.query_transform.query_rewriter import QueryRewriter
    from eval import llm

    subset = budget.plan(s.golden)["subset"]
    picks = []
    for prefix in ("pdf-s", "pdf-m", "pdf-v"):
        picks.append(next(e for e in sorted(subset, key=lambda e: e["id"]) if e["id"].startswith(prefix)))
    direct = RetrievalAgent(HybridRetriever(), Reranker(),
                            QueryRewriter(llm.CachedLLM(s.app_gateway, llm.rewriter_cacheable)))
    ok = True
    for e in picks:
        via_harness = s.pipeline.retrieval_agent.run_agentic_retrieval(e["question"], "")
        via_direct = direct.run_agentic_retrieval(e["question"], "")
        a, b = chunk_ids(via_harness), chunk_ids(via_direct)
        same = a == b and via_harness["queries"] == via_direct["queries"] and via_harness["status"] == via_direct["status"]
        ok &= same
        print(f"{e['id']}: status={via_harness['status']} top chunks identical={same} "
              f"queries={via_harness['queries']}")
        print(f"   top3 {a[:3]}")
    live = sum(not c["cached"] for c in s.app_gateway.calls)
    print(f"new app LLM calls during this check: {live}")
    return 0 if ok else 1


def compare(a, b):
    sa = json.loads((RESULTS_DIR / a / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((RESULTS_DIR / b / "summary.json").read_text(encoding="utf-8"))
    local_latency = ("latency_retrieve_ms", "latency_rerank_ms", "latency_total_ms")  # measured fresh each run
    problems = []
    for block in ("overall", "by_category"):
        pairs = ([(sa[block], sb[block], block)] if block == "overall"
                 else [(sa[block].get(c, {}), sb[block].get(c, {}), c) for c in set(sa[block]) | set(sb[block])])
        for x, y, label in pairs:
            for key in set(x) | set(y):
                if key in local_latency:
                    continue
                if x.get(key) != y.get(key):
                    problems.append(f"{label}/{key}: {x.get(key)} != {y.get(key)}")
    print(f"questions: {sa['questions']['run']} vs {sb['questions']['run']}")
    if problems:
        print("DIFFERENT:\n  " + "\n  ".join(problems[:20]))
        return 1
    print("identical (all metrics except the locally measured retrieve/rerank/total latency)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "retrieval":
        sys.exit(check_retrieval())
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    sys.exit(__doc__)
