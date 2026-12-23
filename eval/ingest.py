"""Ingests the evaluation PDF into its eval_ collection through the app's real ingest path.

    python -m eval.ingest "<pdf>" [--verify-only]

Uses app.main.ingest_pdf(force=True) (loader, chunker, embedding, Qdrant upsert), then checks that
what Qdrant holds equals what the app's own loader and chunker produce for this config: same
chunk count and same chunk-text hash, and that the frozen page text still equals a fresh load.
app.main is imported here, in the ingest process only (it builds a whole pipeline on import);
the evaluation run itself never imports it.
"""
import argparse
import hashlib
import sys
from pathlib import Path


def fingerprint(items):
    """sha256 over (chunk index, page, text) triples in order."""
    digest = hashlib.sha256()
    for index, page, text in items:
        digest.update(f"{index}\t{page}\t{text}\n".encode("utf-8"))
    return digest.hexdigest()


def compare(local, stored):
    """Problems between {"count", "hash"} of the app's own output and of the stored collection."""
    problems = []
    if local["count"] != stored["count"]:
        problems.append(f"chunk count differs: app output {local['count']}, collection {stored['count']}")
    if local["hash"] != stored["hash"]:
        problems.append("chunk text hash differs between the app's own chunking and the collection")
    return problems


def local_fingerprint(pdf_bytes, filename):
    """Count and hash of the chunks the app's own loader + chunker produce."""
    from app.ingestion.chunker import DocumentChunker
    from app.ingestion.pdf_loader import PDFDocumentLoader

    chunks = DocumentChunker.split_documents(PDFDocumentLoader.load_pdf(pdf_bytes, filename))
    items = [(i, c.metadata.get("page"), c.page_content) for i, c in enumerate(chunks)]
    return {"count": len(items), "hash": fingerprint(items)}


def stored_fingerprint(source):
    """Count and hash of the chunks stored in the (eval) collection for this source."""
    from app.config import QDRANT_COLLECTION
    from app.vectordb.vector_store import VectorStoreManager

    client = VectorStoreManager.client()
    rows, offset = [], None
    while True:
        points, offset = client.scroll(
            collection_name=QDRANT_COLLECTION, scroll_filter=VectorStoreManager._source_filter(source),
            with_payload=["chunk_index", "page", "text"], with_vectors=False, limit=256, offset=offset,
        )
        rows += [(p.payload["chunk_index"], p.payload.get("page"), p.payload["text"]) for p in points]
        if offset is None:
            break
    rows.sort(key=lambda r: r[0])
    return {"count": len(rows), "hash": fingerprint(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf")
    parser.add_argument("--verify-only", action="store_true", help="skip ingesting; only check the collection")
    args = parser.parse_args(argv)

    from eval import runtime
    cfg = runtime.EvalConfig()
    collection = runtime.activate(cfg)          # before anything else imports the app
    live = runtime.live_config()
    differing = [f for f in runtime.INGEST_FIELDS if getattr(live, f) != getattr(cfg, f)]
    if differing:
        print(f"Live app settings differ from the eval config in {differing}: {live} vs {cfg}; refusing.")
        return 1
    print(f"collection: {collection}")

    pdf_path = Path(args.pdf)
    pdf_bytes = pdf_path.read_bytes()
    if not args.verify_only:
        from app.main import ingest_pdf

        result = ingest_pdf(pdf_bytes, pdf_path.name, force=True)
        print(f"ingested: {result}")
        if result["failed"]:
            return 1

    from app.ingestion.pdf_loader import PDFDocumentLoader
    from eval.pdf_text import compute_text_hash, extract_pages, load_frozen

    source = PDFDocumentLoader.sanitize_filename(pdf_path.name)
    frozen = load_frozen()
    problems = []
    fresh_hash = compute_text_hash(extract_pages(pdf_bytes, pdf_path.name))
    if fresh_hash != frozen.text_hash:
        problems.append("frozen page text no longer equals a fresh load of the PDF")
    local = local_fingerprint(pdf_bytes, pdf_path.name)
    stored = stored_fingerprint(source)
    problems += compare(local, stored)
    print(f"app output : {local['count']} chunks, hash {local['hash'][:16]}...")
    print(f"collection : {stored['count']} chunks, hash {stored['hash'][:16]}...")
    print(f"page text  : fresh {fresh_hash[:16]}... frozen {frozen.text_hash[:16]}...")
    if problems:
        print("MISMATCH:\n  - " + "\n  - ".join(problems))
        return 1
    print("OK: collection matches the app's own load and chunk output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
