import hashlib
import json

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CONTEXT_HEADER_VERSION,
    EMBEDDING_BACKEND,
    EMBEDDING_MODEL,
)
from app.ingestion.loader import WebDocumentLoader
from app.ingestion.chunker import DocumentChunker
from app.ingestion.pdf_loader import PDF_LOADER_VERSION, PDFDocumentLoader
from app.observability.logger import logger
from app.vectordb.vector_store import VectorStoreManager
from app.generation.generator import ResponseGenerator
from app.memory.conversation_memory import ConversationMemory
from app.llm.llm_provider import get_llm

# Placeholders for global objects
llm = None
memory = None
generator = None


def initialize_system():
    """
    Initializes the RAG components. Called once at startup only.
    """
    global llm, memory, generator

    print("Initializing RAG System components...")
    llm = get_llm()
    memory = ConversationMemory()

    # We pass the memory object to the generator so it persists across chats
    generator = ResponseGenerator(llm, memory)


# Initial boot-up of the system
initialize_system()


def ingest_urls(urls: list):
    """
    Loads, chunks, and stores the given URLs in Qdrant.

    Does NOT call initialize_system(): Qdrant is queried live on every
    search, so newly stored chunks are searchable immediately. Re-running
    initialize_system() here would rebuild the LLM/embedding models for
    nothing and wipe every user's conversation memory on every ingest.

    Returns a dict: {"ingested": [urls], "failed": [{"url", "reason"}], "chunks": n}
    """
    docs, failed = WebDocumentLoader.load_multiple_urls(urls)

    chunk_count = 0
    if docs:
        chunks = DocumentChunker.split_documents(docs)
        if chunks:
            chunk_count = VectorStoreManager.upsert_chunks(chunks)

    ingested = [doc.metadata.get("source") for doc in docs]

    return {
        "ingested": ingested,
        "failed": failed,
        "chunks": chunk_count,
    }


def ingest_config_hash() -> str:
    """Fingerprint of everything that decides what a PDF turns into once
    ingested: chunking, the context header, the embedding model and engine,
    and the loader/extraction version. If it changes, an already-ingested file
    is no longer "the same" and is not skipped."""
    config = {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "context_header": CONTEXT_HEADER_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_backend": EMBEDDING_BACKEND,
        "pdf_loader": PDF_LOADER_VERSION,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def ingest_pdf(file_bytes: bytes, filename: str, progress=None, force: bool = False):
    """
    Loads, chunks, and stores one uploaded PDF in Qdrant.

    Skip rule: if a document with the same filename, the same file content
    (doc_id = sha256 of the bytes) and the same ingest config hash is already
    stored, nothing is done and a result with "skipped": True is returned.
    force=True bypasses that and always re-ingests.

    Re-uploading the same filename otherwise replaces its old chunks (the old
    version is removed only after the new one is fully stored). If the content
    differs from what was stored, that is logged.

    progress, if given, is called as progress(stage, chunks_done, chunks_total)
    with stage "checking", "extracting", "chunking", "storing" or "finalizing".

    Returns a dict: {"ingested": [sources], "failed": [{"source", "reason"}], "chunks": n},
    plus "skipped": True and "message" when the skip rule applied.
    """
    def report(stage, done=0, total=0):
        if progress is not None:
            progress(stage, done, total)

    source = PDFDocumentLoader.sanitize_filename(filename)
    doc_id = hashlib.sha256(file_bytes).hexdigest()
    config_hash = ingest_config_hash()

    report("checking")
    stored = VectorStoreManager.get_source_ingest_info(source)
    if stored and not force:
        if stored["doc_id"] == doc_id and stored["ingest_config_hash"] == config_hash:
            existing = VectorStoreManager.count_source(source)
            logger.info(f"ingest_pdf: '{source}' is already ingested (same content and config); skipping.")
            return {
                "ingested": [source],
                "failed": [],
                "chunks": existing,
                "skipped": True,
                "message": "skipped: already ingested",
            }
    if stored:
        if stored["doc_id"] and stored["doc_id"] != doc_id:
            logger.info(
                f"ingest_pdf: '{source}' re-uploaded with different content "
                f"(doc_id {stored['doc_id'][:12]} -> {doc_id[:12]}); replacing its old chunks."
            )
        elif force:
            logger.info(f"ingest_pdf: '{source}' re-ingested (force).")
        else:
            logger.info(f"ingest_pdf: '{source}' ingest config or format changed; re-ingesting.")

    report("extracting")
    try:
        docs = PDFDocumentLoader.load_pdf(file_bytes, filename)
    except ValueError as e:
        return {
            "ingested": [],
            "failed": [{"source": source, "reason": str(e)}],
            "chunks": 0,
        }

    report("chunking")
    chunks = DocumentChunker.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["ingest_config_hash"] = config_hash
    report("storing", 0, len(chunks))
    chunk_count = VectorStoreManager.upsert_chunks(chunks, progress=progress) if chunks else 0

    return {
        "ingested": [source],
        "failed": [],
        "chunks": chunk_count,
    }


def delete_document(source: str):
    """Removes every stored chunk of the given source (a URL or a PDF filename)."""
    VectorStoreManager.delete_source(source)


def chat(query, session_id="default_session"):
    """
    Routes the query to the generator.
    Returns a dict with "answer" (str) and "sources" (list[str]).
    Streaming is not implemented yet; the response is returned in full.
    """
    return generator.generate_response(query, session_id=session_id)


def chat_stream(query, session_id="default_session"):
    """
    Like chat(), but returns a generator of events: {"type": "token", "text"}
    pieces while the answer is written, then one {"type": "done", ...} event
    with the complete result.
    """
    return generator.stream_response(query, session_id=session_id)


def clear_data():
    """
    The 'Nuke' function:
    1. Deletes and recreates the Qdrant collection.
    2. Clears conversation memory.
    Does NOT rebuild the LLM, memory object, or generator chain -- there is
    nothing in them that depends on what's stored in Qdrant.
    """
    print("Starting full system wipe...")
    VectorStoreManager.clear_database()
    memory.clear_all()
    print("System wipe complete.")