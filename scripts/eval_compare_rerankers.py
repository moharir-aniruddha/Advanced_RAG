"""Checks that the ONNX re-ranker ranks like the original torch one on the golden questions.

    python -m scripts.eval_compare_rerankers

For every golden question it takes the chunks the app's first search finds in the eval collection
(no LLM calls, no Groq quota; the collection is only read), scores them with both re-rankers, and
compares the top results and the relevance-gate decision. It needs both backends installed
(pip install -r requirements-torch.txt). The held-out questions are not used.
"""
import sys

from eval import runtime
from eval.dataset import GOLDEN_PATH, load_json

SCORE_TOLERANCE = 0.01  # raw scores are logits, typically between -12 and +9


def chunk_id(doc):
    return (doc.metadata.get("source"), doc.metadata.get("chunk_index"))


def unique(docs):
    seen, out = set(), []
    for doc in docs:
        if chunk_id(doc) not in seen:
            seen.add(chunk_id(doc))
            out.append(doc)
    return out


def main():
    # The eval collection must be selected before any app module is imported.
    collection = runtime.activate(runtime.EvalConfig())
    from app.config import FINAL_TOP_K, MIN_RELEVANCE_SCORE
    from app.reranking.reranker import Reranker
    from app.retrieval.hybrid_retriever import HybridRetriever

    torch_ranker, onnx_ranker = Reranker("torch"), Reranker("onnx")
    retriever = HybridRetriever()
    golden = load_json(GOLDEN_PATH)
    print(f"collection {collection}, {len(golden)} golden questions, top {FINAL_TOP_K}, gate {MIN_RELEVANCE_SCORE}\n")

    problems = []
    worst_diff = 0.0
    same_order = same_set = same_gate = 0
    for entry in golden:
        docs = unique(retriever.retrieve(entry["question"]))
        if not docs:
            problems.append((entry["id"], "no chunks retrieved"))
            continue
        a = torch_ranker.rerank([entry["question"]], docs)
        b = onnx_ranker.rerank([entry["question"]], docs)
        ids_a, ids_b = [chunk_id(d) for d, _ in a], [chunk_id(d) for d, _ in b]
        diff = max(abs(float(sa) - float(sb)) for (_, sa), (_, sb) in zip(a, b))
        worst_diff = max(worst_diff, diff)
        gate_a, gate_b = float(a[0][1]) >= MIN_RELEVANCE_SCORE, float(b[0][1]) >= MIN_RELEVANCE_SCORE
        same_order += ids_a == ids_b
        same_set += set(ids_a) == set(ids_b)
        same_gate += gate_a == gate_b
        if ids_a != ids_b or gate_a != gate_b or diff > SCORE_TOLERANCE:
            problems.append((entry["id"], f"order same={ids_a == ids_b}, gate {gate_a}/{gate_b}, max score diff {diff:.4f}"))

    n = len(golden)
    print(f"same top-{FINAL_TOP_K} order:   {same_order}/{n}")
    print(f"same top-{FINAL_TOP_K} chunks:  {same_set}/{n}")
    print(f"same gate decision: {same_gate}/{n}")
    print(f"largest score difference on any chunk: {worst_diff:.5f}")
    for question_id, text in problems:
        print(f"  DIFFERENCE {question_id}: {text}")
    print("\nRESULT:", "identical" if not problems else f"{len(problems)} question(s) differ")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
