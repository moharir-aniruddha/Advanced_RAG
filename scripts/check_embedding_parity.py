"""Checks that the ONNX embedding backend matches the torch one.

Takes real chunks from a PDF (real loader + chunker, so the context header is
included), embeds them with both backends and reports:

1. cosine similarity between the two vectors of the same chunk (min and mean);
2. whether a brute-force dense top-5 search returns the same chunks with both
   backends, for 20 queries (the first sentence of 20 random chunks).

Pass rule: min cosine >= 0.999 AND top-5 identical for at least 19 of 20 queries.
"Identical" means the same set of 5 chunks; the stricter same-order count is
reported too.

Usage:
    python -m scripts.check_embedding_parity path/to/file.pdf [--corpus 1000]

The corpus is a random sample of the PDF's chunks (default 1000, which includes
the chunks the queries come from). Nothing is written to Qdrant.
"""
import argparse
import random
import re
import sys
import time

import numpy as np

MIN_COSINE = 0.999
MIN_IDENTICAL_QUERIES = 19
N_QUERIES = 20
TOP_K = 5


def first_sentence(chunk_text):
    # Chunks start with the "Document: ...\n\n" context header; skip it.
    body = chunk_text.split("\n\n", 1)[-1]
    body = " ".join(body.split())
    return re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--corpus", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from app.embeddings.embedding_model import get_embedding_model
    from app.ingestion.chunker import DocumentChunker
    from app.ingestion.pdf_loader import PDFDocumentLoader

    with open(args.pdf, "rb") as f:
        docs = PDFDocumentLoader.load_pdf(f.read(), "parity.pdf")
    chunks = DocumentChunker.split_documents(docs)
    rng = random.Random(args.seed)
    corpus = rng.sample(chunks, min(args.corpus, len(chunks)))
    texts = [c.page_content for c in corpus]
    print(f"{len(chunks)} chunks in the PDF; corpus sample: {len(texts)}")

    query_chunks = rng.sample(range(len(texts)), N_QUERIES)
    queries = [first_sentence(texts[i]) for i in query_chunks]

    vectors = {}
    queries_vec = {}
    for backend in ("torch", "onnx"):
        model = get_embedding_model(backend)
        t0 = time.perf_counter()
        vectors[backend] = np.array(model.embed_documents(texts), dtype=np.float64)
        elapsed = time.perf_counter() - t0
        queries_vec[backend] = np.array([model.embed_query(q) for q in queries], dtype=np.float64)
        print(f"{backend:6s} embedded {len(texts)} chunks in {elapsed:.1f}s "
              f"({1000 * elapsed / len(texts):.1f} ms/chunk); "
              f"vector norm range {np.linalg.norm(vectors[backend], axis=1).min():.4f}"
              f"-{np.linalg.norm(vectors[backend], axis=1).max():.4f}")

    a, b = vectors["torch"], vectors["onnx"]
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    q_cos = (queries_vec["torch"] * queries_vec["onnx"]).sum(axis=1) / (
        np.linalg.norm(queries_vec["torch"], axis=1) * np.linalg.norm(queries_vec["onnx"], axis=1))
    print(f"\ncosine(torch, onnx) over chunks:  min {cos.min():.6f}  mean {cos.mean():.6f}")
    print(f"cosine(torch, onnx) over queries: min {q_cos.min():.6f}  mean {q_cos.mean():.6f}")

    same_set = same_order = 0
    for qi in range(N_QUERIES):
        tops = {}
        for backend in ("torch", "onnx"):
            scores = vectors[backend] @ queries_vec[backend][qi]
            tops[backend] = [int(i) for i in np.argsort(-scores)[:TOP_K]]
        same_set += set(tops["torch"]) == set(tops["onnx"])
        same_order += tops["torch"] == tops["onnx"]
        if set(tops["torch"]) != set(tops["onnx"]):
            print(f"  query {qi} differs: torch {tops['torch']} vs onnx {tops['onnx']}")
    print(f"top-{TOP_K} identical (same set): {same_set}/{N_QUERIES}   same order too: {same_order}/{N_QUERIES}")

    passed = cos.min() >= MIN_COSINE and same_set >= MIN_IDENTICAL_QUERIES
    print(f"\nRULE: min cosine >= {MIN_COSINE} AND identical top-{TOP_K} for >= {MIN_IDENTICAL_QUERIES}/{N_QUERIES} queries")
    print("RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
