from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel
from typing import List
import uvicorn

from app.main import ingest_urls, ingest_pdf, delete_document, chat as rag_chat, clear_data
from app.config import MAX_URLS_PER_REQUEST, MAX_UPLOAD_BYTES
from app.vectordb.vector_store import VectorStoreManager
from app.observability.logger import logger

app = FastAPI(title="Advanced RAG Chatbot API")

UPLOAD_READ_CHUNK_BYTES = 64 * 1024


# Data models for requests
class IngestRequest(BaseModel):
    urls: List[str]


class ChatRequest(BaseModel):
    session_id: str
    query: str


@app.post("/ingest")
def handle_ingestion(request: IngestRequest):
    if not request.urls:
        raise HTTPException(status_code=400, detail="'urls' must not be empty.")

    if len(request.urls) > MAX_URLS_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"Too many URLs: got {len(request.urls)}, max is {MAX_URLS_PER_REQUEST}."
        )

    try:
        result = ingest_urls(request.urls)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during ingestion")
        raise HTTPException(status_code=500, detail="Ingestion failed due to an internal error.")

    if not result["ingested"]:
        raise HTTPException(
            status_code=422,
            detail={"message": "No URLs could be ingested.", "failed": result["failed"]}
        )

    return result


@app.post("/upload")
def handle_upload(file: UploadFile = File(...)):
    # Content-type and extension are client-controlled, so neither is checked
    # here; the loader validates the PDF magic bytes.
    try:
        chunks = []
        total = 0
        while True:
            block = file.file.read(UPLOAD_READ_CHUNK_BYTES)
            if not block:
                break
            total += len(block)
            if total > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
                )
            chunks.append(block)
        file_bytes = b"".join(chunks)
    finally:
        file.file.close()

    try:
        result = ingest_pdf(file_bytes, file.filename or "")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during PDF upload")
        raise HTTPException(status_code=500, detail="Upload failed due to an internal error.")

    if not result["ingested"]:
        raise HTTPException(status_code=422, detail=result["failed"][0]["reason"])

    return result


@app.delete("/documents")
def handle_delete_document(source: str = Query(..., min_length=1)):
    try:
        delete_document(source)
        return {"message": f"Deleted '{source}'.", "source": source}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error deleting document")
        raise HTTPException(status_code=500, detail="Delete failed due to an internal error.")


@app.post("/chat")
def handle_chat(request: ChatRequest):
    try:
        return rag_chat(request.query, session_id=request.session_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during chat")
        raise HTTPException(status_code=500, detail="Chat failed due to an internal error.")


@app.post("/clear")
def handle_clear():
    """
    Endpoint to trigger a full system wipe.
    Clears the Qdrant collection and conversation memory.
    """
    try:
        clear_data()
        return {"message": "Knowledge base and memory cleared successfully."}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during clear")
        raise HTTPException(status_code=500, detail="Clear failed due to an internal error.")


@app.get("/health")
def health():
    """Checks that Qdrant is reachable and configured."""
    try:
        VectorStoreManager.client().get_collections()
        return {"status": "ok"}
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail="Qdrant is unreachable.")


@app.get("/stats")
def stats():
    try:
        documents = VectorStoreManager.list_documents()
        return {
            "chunks": VectorStoreManager.count(),
            "sources": [d["source"] for d in documents],
            "documents": documents,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error fetching stats")
        raise HTTPException(status_code=500, detail="Could not fetch stats due to an internal error.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
