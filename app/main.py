from app.ingestion.loader import WebDocumentLoader
from app.ingestion.chunker import DocumentChunker
from app.ingestion.pdf_loader import PDFDocumentLoader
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


def ingest_pdf(file_bytes: bytes, filename: str, progress=None):
    """
    Loads, chunks, and stores one uploaded PDF in Qdrant.

    Re-uploading the same filename replaces its old chunks (upsert_chunks
    deletes by source first). If the content differs from what was stored,
    that is logged.

    progress, if given, is called as progress(stage, chunks_done, chunks_total)
    with stage "extracting", "chunking", "storing" or "finalizing".

    Returns a dict: {"ingested": [sources], "failed": [{"source", "reason"}], "chunks": n}
    """
    def report(stage, done=0, total=0):
        if progress is not None:
            progress(stage, done, total)

    report("extracting")
    try:
        docs = PDFDocumentLoader.load_pdf(file_bytes, filename)
    except ValueError as e:
        return {
            "ingested": [],
            "failed": [{
                "source": PDFDocumentLoader.sanitize_filename(filename),
                "reason": str(e),
            }],
            "chunks": 0,
        }

    source = docs[0].metadata["source"]
    new_doc_id = docs[0].metadata["doc_id"]

    old_doc_id = VectorStoreManager.get_source_doc_id(source)
    if old_doc_id and old_doc_id != new_doc_id:
        logger.info(
            f"ingest_pdf: '{source}' re-uploaded with different content "
            f"(doc_id {old_doc_id[:12]} -> {new_doc_id[:12]}); replacing its old chunks."
        )

    report("chunking")
    chunks = DocumentChunker.split_documents(docs)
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