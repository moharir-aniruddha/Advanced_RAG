"""Throwaway profiler for the PDF ingest path. Not part of the app.

Runs the same steps as POST /upload -> ingest_pdf -> upsert_chunks, but times
each stage separately, using the app's own functions.

Usage:
    python -m scripts.profile_pdf_ingest path/to/file.pdf --qdrant memory
    python -m scripts.profile_pdf_ingest path/to/file.pdf --qdrant cloud

--qdrant memory  in-process Qdrant: no network, so the upsert numbers only show
                 CPU cost (NOT what your cloud cluster will do).
--qdrant cloud   your real cluster, but in a scratch collection
                 ("profile_scratch") that is deleted at the end. Your real
                 collection is never touched.
"""
import argparse
import os
import sys
import time
import uuid

SCRATCH_COLLECTION = "profile_scratch"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--qdrant", choices=["memory", "cloud"], default="memory")
    p.add_argument("--runs", type=int, default=2)
    return p.parse_args()


ARGS = parse_args()

# Must be set before the app is imported: config reads it at import time, and
# load_dotenv() does not override variables that are already set.
os.environ["QDRANT_COLLECTION"] = SCRATCH_COLLECTION

import torch  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, QDRANT_COLLECTION  # noqa: E402
from app.ingestion import pdf_loader  # noqa: E402
from app.ingestion.chunker import DocumentChunker  # noqa: E402
from app.ingestion.pdf_loader import PDFDocumentLoader  # noqa: E402
from app.vectordb import vector_store  # noqa: E402
from app.vectordb.vector_store import VectorStoreManager as V  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

assert QDRANT_COLLECTION == SCRATCH_COLLECTION, "refusing to profile on a non-scratch collection"


class Timer:
    def __init__(self):
        self.stages = []

    def run(self, name, fn):
        start = time.perf_counter()
        out = fn()
        self.stages.append((name, time.perf_counter() - start))
        return out


def profile_once(file_bytes, filename, n_run):
    t = Timer()
    extra = {}

    # 1. file read + validation (the bytes are already read from disk by main)
    t.run("1 validation", lambda: PDFDocumentLoader.validate(file_bytes))

    # 2. text extraction (pypdf, per page)
    reader = t.run("2a open/parse PDF", lambda: PDFDocumentLoader._open(file_bytes))
    pages = t.run("2b extract text", lambda: PDFDocumentLoader._extract_page_lines(reader))

    # 3. cleaning (hyphen joining, header/footer detection)
    page_texts = t.run("3 cleaning", lambda: PDFDocumentLoader._clean_pages(pages))
    docs = [
        Document(page_content=text, metadata={
            "source": filename, "source_type": "pdf", "page": n,
            "doc_id": "profile"})
        for n, text in enumerate(page_texts, start=1)
        if len(text) >= pdf_loader.MIN_PAGE_CHARS
    ]

    # 4. chunking
    chunks = t.run("4 chunking", lambda: DocumentChunker.split_documents(docs))
    texts = [c.page_content for c in chunks]

    # models are loaded lazily on first use; time that separately so it does not
    # pollute the embedding numbers
    t.run("  (model load: dense)", V._dense)
    t.run("  (model load: sparse)", V._sparse)

    # 5. dense embedding (exactly what upsert_chunks calls)
    dense = t.run("5 dense embedding", lambda: V._dense().embed_documents(texts))

    # 6. sparse BM25 embedding
    sparse = t.run("6 sparse BM25", lambda: list(V._sparse().embed(texts)))

    # 7. delete_source + upserts
    client = V.client()
    t.run("7a ensure_collection", V.ensure_collection)
    t.run("7b delete_source", lambda: V.delete_source(filename))

    def build_points():
        pts = []
        for i, (chunk, d, s) in enumerate(zip(chunks, dense, sparse)):
            pts.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{filename}#{i}")),
                vector={"dense": d, "bm25": V._to_sparse_vector(s)},
                payload={**chunk.metadata, "source": filename, "chunk_index": i,
                         "text": chunk.page_content},
            ))
        return pts

    points = t.run("7c build points", build_points)

    call_times = []

    def upsert_all():
        for start in range(0, len(points), vector_store.UPSERT_BATCH_SIZE):
            batch = points[start:start + vector_store.UPSERT_BATCH_SIZE]
            c0 = time.perf_counter()
            client.upsert(collection_name=QDRANT_COLLECTION, points=batch, wait=True)
            call_times.append(time.perf_counter() - c0)

    t.run("7d upserts (wait=True)", upsert_all)

    # 8. the app's real path: embed + upload overlapped, new replace order.
    # Replaces the points written by stage 7 (same source).
    t.run("8 REAL upsert_chunks (overlap)", lambda: V.upsert_chunks(chunks))

    try:
        from sentence_transformers import SentenceTransformer
        import inspect
        batch = inspect.signature(SentenceTransformer.encode).parameters["batch_size"].default
    except Exception:  # noqa: BLE001
        batch = "unknown"

    extra.update(
        pages=len(pages),
        text_pages=len(docs),
        chars=sum(len(d.page_content) for d in docs),
        chunks=len(chunks),
        avg_chunk_chars=round(sum(len(x) for x in texts) / max(len(texts), 1)),
        upsert_calls=len(call_times),
        upsert_batch_size=vector_store.UPSERT_BATCH_SIZE,
        upsert_call_mean=sum(call_times) / max(len(call_times), 1),
        upsert_call_max=max(call_times, default=0.0),
        encode_batch_size=batch,
    )
    return t.stages, extra


def print_report(stages, extra, n_run, read_seconds):
    counted = [(n, s) for n, s in stages if not n.startswith("  (") and not n.startswith("8 ")]
    total = sum(s for _, s in counted) + read_seconds
    real_path = dict(stages).get("8 REAL upsert_chunks (overlap)")
    print(f"\n=== run {n_run} ===")
    print(f"{'stage':28s} {'seconds':>9s} {'%':>6s}")
    print(f"{'0 file read from disk':28s} {read_seconds:9.2f} {100 * read_seconds / total:5.1f}%")
    for name, secs in stages:
        pct = "" if name.startswith("  (") or name.startswith("8 ") else f"{100 * secs / total:5.1f}%"
        print(f"{name:28s} {secs:9.2f} {pct:>6s}")
    print(f"{'TOTAL stages 0-7 (sequential)':28s} {total:9.2f}")
    if real_path is not None:
        before_embed = sum(sec for n, sec in counted if n[0] in "1234") + read_seconds
        print(f"{'TOTAL with real overlap path':28s} {before_embed + real_path:9.2f}   "
              f"(stages 0-4 + stage 8)")
    chunks = extra["chunks"]
    dense = dict(stages)["5 dense embedding"]
    print(f"time per chunk (dense): {1000 * dense / max(chunks, 1):.1f} ms; "
          f"chunks/sec: {chunks / dense:.1f}")


def main():
    path = ARGS.pdf
    filename = os.path.basename(path)

    if ARGS.qdrant == "memory":
        V._client = QdrantClient(":memory:")
        print("Qdrant: in-process (CPU cost only, no network)")
    else:
        print(f"Qdrant: cloud cluster, scratch collection '{SCRATCH_COLLECTION}'")
        V.client()  # raises a clear error if QDRANT_URL / key are missing

    print(f"CPU logical cores: {os.cpu_count()}  torch {torch.__version__}  "
          f"torch.get_num_threads()={torch.get_num_threads()}  "
          f"interop={torch.get_num_interop_threads()}  cuda={torch.cuda.is_available()}")
    print(f"CHUNK_SIZE={CHUNK_SIZE} CHUNK_OVERLAP={CHUNK_OVERLAP}")

    r0 = time.perf_counter()
    with open(path, "rb") as f:
        file_bytes = f.read()
    read_seconds = time.perf_counter() - r0
    print(f"file: {filename}  {len(file_bytes) / 1e6:.2f} MB")

    try:
        for n in range(1, ARGS.runs + 1):
            stages, extra = profile_once(file_bytes, filename, n)
            print_report(stages, extra, n, read_seconds)
            if n == 1:
                print(f"pages={extra['pages']} text_pages={extra['text_pages']} "
                      f"chars={extra['chars']} chunks={extra['chunks']} "
                      f"avg_chunk_chars={extra['avg_chunk_chars']}")
                print(f"dense encode batch_size (sentence-transformers default)="
                      f"{extra['encode_batch_size']}")
            print(f"upserts: {extra['upsert_calls']} calls x batch {extra['upsert_batch_size']}, "
                  f"mean {extra['upsert_call_mean']:.2f}s, max {extra['upsert_call_max']:.2f}s")
    finally:
        if ARGS.qdrant == "cloud":
            # Only ever delete the scratch collection.
            client = V.client()
            if QDRANT_COLLECTION == SCRATCH_COLLECTION and client.collection_exists(SCRATCH_COLLECTION):
                client.delete_collection(SCRATCH_COLLECTION)
                print(f"\nDeleted scratch collection '{SCRATCH_COLLECTION}'.")


if __name__ == "__main__":
    sys.exit(main())
