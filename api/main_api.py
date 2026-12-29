import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.main import ingest_urls, ingest_pdf, delete_document, chat as rag_chat, chat_stream as rag_chat_stream, clear_data
from app.config import (
    CORS_ALLOW_ORIGINS,
    MAX_PENDING_UPLOADS,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_JOBS_KEPT,
    MAX_URLS_PER_REQUEST,
    PORT,
    UPLOAD_JOB_TTL_SECONDS,
)
from app.ingestion.pdf_loader import PDFDocumentLoader
from app.vectordb.vector_store import VectorStoreManager
from app.observability.logger import logger
from api.security import (
    check_access,
    check_startup,
    key_required,
    limit_chat,
    limit_guest_uploads,
    require_access_key,
    require_owner,
)

UPLOAD_READ_CHUNK_BYTES = 64 * 1024

# One worker: embedding is CPU-heavy, so uploads are processed one at a time,
# in the order they arrive. Job records live in memory only; a restart loses
# queued and running jobs.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-ingest")
_jobs = {}
_jobs_lock = threading.Lock()
ACTIVE_STATUSES = ("queued", "running")


@asynccontextmanager
async def lifespan(_app):
    check_startup()  # in production this stops the server if ACCESS_KEY is missing or too short
    yield
    _executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="Advanced RAG Chatbot API", lifespan=lifespan)

# Lets a browser page served from another address (the React frontend) call this API.
# Only the addresses listed in CORS_ALLOW_ORIGINS are allowed, not every website.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    allow_credentials=False,
)


def _prune_jobs():
    """Drops finished jobs past their TTL, then the oldest finished ones if
    too many are kept. Caller holds _jobs_lock."""
    now = time.time()
    finished = [
        (job["finished_at"], job_id) for job_id, job in _jobs.items()
        if job["status"] not in ACTIVE_STATUSES
    ]
    for finished_at, job_id in finished:
        if now - finished_at > UPLOAD_JOB_TTL_SECONDS:
            del _jobs[job_id]

    finished = sorted(
        (job["finished_at"], job_id) for job_id, job in _jobs.items()
        if job["status"] not in ACTIVE_STATUSES
    )
    while len(_jobs) > MAX_UPLOAD_JOBS_KEPT and finished:
        del _jobs[finished.pop(0)[1]]


def _finish_job(job_id, status, result=None, error=None):
    with _jobs_lock:
        job = _jobs[job_id]
        job.update(status=status, result=result, error=error, finished_at=time.time())


def _set_progress(job_id, stage, chunks_done, chunks_total):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["progress"] = {
                "stage": stage,
                "chunks_done": chunks_done,
                "chunks_total": chunks_total,
            }


def _run_ingest_job(job_id):
    with _jobs_lock:
        job = _jobs[job_id]
        # Release the file bytes as soon as the worker owns them.
        file_bytes = job.pop("file_bytes")
        job["status"] = "running"
        filename = job["filename"]
        force = job["force"]

    try:
        result = ingest_pdf(
            file_bytes, filename,
            progress=lambda stage, done, total: _set_progress(job_id, stage, done, total),
            force=force,
        )
    except ValueError as e:
        _finish_job(job_id, "failed", error=str(e))
        return
    except Exception:
        logger.exception("Unexpected error during background PDF ingestion")
        _finish_job(job_id, "failed", error="Upload failed due to an internal error.")
        return

    if not result["ingested"]:
        _finish_job(job_id, "failed", error=result["failed"][0]["reason"])
    else:
        _finish_job(job_id, "done", result=result)


# Data models for requests
class IngestRequest(BaseModel):
    urls: List[str]


class ChatRequest(BaseModel):
    session_id: str
    query: str


@app.post("/ingest", dependencies=[Depends(require_access_key), Depends(limit_guest_uploads)])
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


@app.post("/upload", status_code=202, dependencies=[Depends(require_access_key), Depends(limit_guest_uploads)])
def handle_upload(file: UploadFile = File(...), force: bool = Form(False)):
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

    # Cheap checks up front so a bad file is rejected immediately; the slow
    # part (text extraction, embedding, storing) runs in the background.
    try:
        PDFDocumentLoader.validate(file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    filename = PDFDocumentLoader.sanitize_filename(file.filename or "")
    job_id = uuid.uuid4().hex

    with _jobs_lock:
        _prune_jobs()
        active = [j for j in _jobs.values() if j["status"] in ACTIVE_STATUSES]
        if any(j["filename"] == filename for j in active):
            raise HTTPException(
                status_code=409,
                detail=f"'{filename}' is already being processed. Wait for it to finish.",
            )
        if len(active) >= MAX_PENDING_UPLOADS:
            raise HTTPException(
                status_code=429,
                detail="Too many uploads are waiting. Try again once some have finished.",
            )
        _jobs[job_id] = {
            "status": "queued",
            "filename": filename,
            "force": force,
            "file_bytes": file_bytes,
            "result": None,
            "error": None,
            "progress": {"stage": "queued", "chunks_done": 0, "chunks_total": 0},
            "created_at": time.time(),
            "finished_at": None,
        }

    try:
        _executor.submit(_run_ingest_job, job_id)
    except RuntimeError:
        _finish_job(job_id, "failed", error="The server is shutting down.")
        raise HTTPException(status_code=503, detail="The server is shutting down.")

    return {"job_id": job_id, "status": "queued", "filename": filename}


@app.get("/upload/{job_id}", dependencies=[Depends(require_access_key)])
def handle_upload_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown or expired upload job.")
        return {
            "job_id": job_id,
            "status": job["status"],
            "filename": job["filename"],
            "progress": job["progress"],
            "result": job["result"],
            "error": job["error"],
        }


@app.delete("/documents", dependencies=[Depends(require_owner)])
def handle_delete_document(source: str = Query(..., min_length=1)):
    try:
        delete_document(source)
        return {"message": f"Deleted '{source}'.", "source": source}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error deleting document")
        raise HTTPException(status_code=500, detail="Delete failed due to an internal error.")


@app.post("/chat", dependencies=[Depends(limit_chat)])
def handle_chat(request: ChatRequest):
    try:
        return rag_chat(request.query, session_id=request.session_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Unexpected error during chat")
        raise HTTPException(status_code=500, detail="Chat failed due to an internal error.")


@app.post("/chat/stream", dependencies=[Depends(limit_chat)])
def handle_chat_stream(request: ChatRequest):
    """Same as /chat, but the answer is sent while it is being written: one JSON
    event per line (application/x-ndjson). Events: {"type": "token", "text"},
    then {"type": "done", "answer", "sources", "citations", "timings"}, or
    {"type": "error", "message"} if something fails."""
    def events():
        try:
            for event in rag_chat_stream(request.query, session_id=request.session_id):
                yield json.dumps(event) + "\n"
        except ValueError as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
        except Exception:
            logger.exception("Unexpected error during streaming chat")
            yield json.dumps({"type": "error", "message": "Chat failed due to an internal error."}) + "\n"

    # The headers ask proxies not to hold the response back, so pieces arrive immediately.
    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/clear", dependencies=[Depends(require_owner)])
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


@app.get("/auth/check")
def auth_check(request: Request):
    """Tells the website whether a key is needed and what the key it sent allows.
    level: "owner", "guest" or "none"; name and expires_at (unix seconds) are set for a guest;
    reason says why a code was refused ("invalid", "expired" or "blocked")."""
    access = check_access(request)
    return {
        "key_required": key_required(),
        "unlocked": access.level != "none",
        "level": access.level,
        "name": access.name,
        "expires_at": access.expires_at,
        "reason": access.reason,
    }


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
    # 0.0.0.0 = reachable from outside the machine/container (needed on a server); the host sets PORT.
    uvicorn.run(app, host="0.0.0.0", port=PORT)
