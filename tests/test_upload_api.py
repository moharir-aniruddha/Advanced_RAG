import importlib
import sys
import threading
import time
import types
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF

STUBBED = {
    "app.llm.llm_provider": "get_llm",
    "app.generation.generator": "ResponseGenerator",
    "app.memory.conversation_memory": "ConversationMemory",
}


def make_pdf(text="This sentence is the body text of the page."):
    pdf = FPDF()
    pdf.set_font("helvetica", size=11)
    pdf.add_page()
    if text:
        pdf.cell(0, 8, text)
    return bytes(pdf.output())


@pytest.fixture
def api(monkeypatch):
    """api.main_api imported with the LLM/generator/memory stubbed out, so no
    models load and nothing talks to Qdrant."""
    for name, attr in STUBBED.items():
        module = types.ModuleType(name)
        setattr(module, attr, MagicMock())
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)

    module = importlib.import_module("api.main_api")
    yield module

    module._executor.shutdown(wait=True, cancel_futures=True)
    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)


@pytest.fixture
def client(api):
    return TestClient(api.app, raise_server_exceptions=False)


def upload(client, data=None, name="policy.pdf", content_type="application/pdf"):
    data = make_pdf() if data is None else data
    return client.post("/upload", files={"file": (name, data, content_type)})


def wait_for(client, job_id, timeout=5.0):
    """Polls the status endpoint until the job leaves queued/running."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/upload/{job_id}").json()
        if body["status"] not in ("queued", "running"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


def ok_ingest(file_bytes, filename, progress=None, force=False):
    return {"ingested": [filename], "failed": [], "chunks": 4}


def blocking_ingest(release):
    """An ingest_pdf stand-in that holds the worker until `release` is set."""
    def fake(file_bytes, filename, progress=None, force=False):
        release.wait(timeout=10)
        return {"ingested": [filename], "failed": [], "chunks": 1}
    return fake


def test_upload_returns_202_then_job_completes(api, client, monkeypatch):
    seen = {}

    def fake_ingest_pdf(file_bytes, filename, progress=None, force=False):
        seen["args"] = (file_bytes, filename)
        return {"ingested": ["policy.pdf"], "failed": [], "chunks": 4}

    monkeypatch.setattr(api, "ingest_pdf", fake_ingest_pdf)
    data = make_pdf()

    response = upload(client, data)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued" and body["filename"] == "policy.pdf"

    final = wait_for(client, body["job_id"])
    assert final["status"] == "done"
    assert final["result"] == {"ingested": ["policy.pdf"], "failed": [], "chunks": 4}
    assert seen["args"] == (data, "policy.pdf")


def test_status_reports_progress_while_running_and_when_queued(api, client, monkeypatch):
    reached = threading.Event()
    release = threading.Event()

    def fake(file_bytes, filename, progress=None, force=False):
        progress("extracting", 0, 0)
        progress("storing", 0, 600)
        progress("storing", 256, 600)
        reached.set()
        release.wait(timeout=10)
        return {"ingested": [filename], "failed": [], "chunks": 600}

    monkeypatch.setattr(api, "ingest_pdf", fake)

    first = upload(client, name="a.pdf").json()["job_id"]
    reached.wait(timeout=5)
    second = upload(client, name="b.pdf").json()["job_id"]

    running = client.get(f"/upload/{first}").json()
    queued = client.get(f"/upload/{second}").json()
    release.set()
    wait_for(client, first)
    wait_for(client, second)

    assert running["status"] == "running"
    assert running["progress"] == {"stage": "storing", "chunks_done": 256, "chunks_total": 600}
    assert queued["progress"] == {"stage": "queued", "chunks_done": 0, "chunks_total": 0}


def test_force_form_field_reaches_ingest(api, client, monkeypatch):
    seen = []

    def fake(file_bytes, filename, progress=None, force=False):
        seen.append(force)
        return {"ingested": [filename], "failed": [], "chunks": 1}

    monkeypatch.setattr(api, "ingest_pdf", fake)

    plain = upload(client, name="a.pdf").json()["job_id"]
    wait_for(client, plain)
    forced = client.post(
        "/upload", data={"force": "true"}, files={"file": ("b.pdf", make_pdf(), "application/pdf")}
    ).json()["job_id"]
    wait_for(client, forced)

    assert seen == [False, True]


def test_skipped_result_is_a_successful_job(api, client, monkeypatch):
    skipped = {"ingested": ["a.pdf"], "failed": [], "chunks": 12, "skipped": True,
               "message": "skipped: already ingested"}
    monkeypatch.setattr(api, "ingest_pdf", lambda b, n, progress=None, force=False: skipped)

    final = wait_for(client, upload(client, name="a.pdf").json()["job_id"])

    assert final["status"] == "done"
    assert final["result"]["skipped"] is True


def test_file_bytes_are_released_once_the_job_starts(api, client, monkeypatch):
    monkeypatch.setattr(api, "ingest_pdf", ok_ingest)

    job_id = upload(client).json()["job_id"]
    wait_for(client, job_id)

    assert "file_bytes" not in api._jobs[job_id]


def test_upload_over_limit_is_413_and_never_queued(api, client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100_000)
    monkeypatch.setattr(api, "ingest_pdf", MagicMock())

    response = upload(client, b"%PDF-" + b"0" * 100_000)

    assert response.status_code == 413
    assert api._jobs == {}


def test_upload_exactly_at_limit_is_accepted(api, client, monkeypatch):
    data = make_pdf()
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", len(data))
    monkeypatch.setattr(api.PDFDocumentLoader, "validate", staticmethod(lambda b: None))
    monkeypatch.setattr(api, "ingest_pdf", ok_ingest)

    assert upload(client, data).status_code == 202


def test_not_a_pdf_rejected_immediately_despite_pdf_content_type_and_extension(api, client, monkeypatch):
    monkeypatch.setattr(api, "ingest_pdf", MagicMock())

    response = upload(client, b"<html>not a pdf</html>", name="fake.pdf", content_type="application/pdf")

    assert response.status_code == 422
    assert "not a PDF" in response.json()["detail"]
    assert api._jobs == {}
    api.ingest_pdf.assert_not_called()


def test_a_real_pdf_with_wrong_name_and_type_is_accepted(api, client, monkeypatch):
    monkeypatch.setattr(api, "ingest_pdf", ok_ingest)

    response = upload(client, name="notes.txt", content_type="text/plain")

    assert response.status_code == 202


def test_pdf_without_text_fails_the_job_with_the_loader_message(api, client, monkeypatch):
    # Real ingest_pdf: the blank PDF passes the upfront checks, then the loader
    # finds no text. Nothing is stored.
    monkeypatch.setattr(api.VectorStoreManager, "upsert_chunks", MagicMock())

    job_id = upload(client, make_pdf(text="")).json()["job_id"]
    final = wait_for(client, job_id)

    assert final["status"] == "failed"
    assert "no extractable text" in final["error"]
    api.VectorStoreManager.upsert_chunks.assert_not_called()


def test_value_error_in_job_is_reported_with_message(api, client, monkeypatch):
    def boom(b, n, progress=None, force=False):
        raise ValueError("QDRANT_URL and QDRANT_API_KEY are not set.")

    monkeypatch.setattr(api, "ingest_pdf", boom)

    final = wait_for(client, upload(client).json()["job_id"])

    assert final["status"] == "failed"
    assert final["error"] == "QDRANT_URL and QDRANT_API_KEY are not set."


def test_unexpected_error_in_job_is_generic(api, client, monkeypatch):
    def boom(b, n, progress=None, force=False):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(api, "ingest_pdf", boom)

    final = wait_for(client, upload(client).json()["job_id"])

    assert final["status"] == "failed"
    assert "secret internal detail" not in str(final)


def test_a_failed_job_does_not_block_the_next_one(api, client, monkeypatch):
    calls = []

    def flaky(b, n, progress=None, force=False):
        calls.append(n)
        if n == "a.pdf":
            raise RuntimeError("x")
        return {"ingested": [n], "failed": [], "chunks": 1}

    monkeypatch.setattr(api, "ingest_pdf", flaky)

    first = upload(client, name="a.pdf").json()["job_id"]
    second = upload(client, name="b.pdf").json()["job_id"]

    assert wait_for(client, first)["status"] == "failed"
    assert wait_for(client, second)["status"] == "done"
    assert calls == ["a.pdf", "b.pdf"]


def test_jobs_run_one_at_a_time_in_order(api, client, monkeypatch):
    release = threading.Event()
    order = []
    running = []

    def fake(b, n, progress=None, force=False):
        running.append(n)
        assert len(running) == 1, "two jobs ran at once"
        release.wait(timeout=10)
        order.append(n)
        running.remove(n)
        return {"ingested": [n], "failed": [], "chunks": 1}

    monkeypatch.setattr(api, "ingest_pdf", fake)

    ids = [upload(client, name=f"{n}.pdf").json()["job_id"] for n in "abc"]
    release.set()
    for job_id in ids:
        assert wait_for(client, job_id)["status"] == "done"

    assert order == ["a.pdf", "b.pdf", "c.pdf"]


def test_same_filename_in_flight_is_409_then_allowed_after_it_finishes(api, client, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(api, "ingest_pdf", blocking_ingest(release))

    first = upload(client, name="policy.pdf")
    duplicate = upload(client, name="../x/policy.pdf")

    assert first.status_code == 202
    assert duplicate.status_code == 409

    release.set()
    wait_for(client, first.json()["job_id"])
    assert upload(client, name="policy.pdf").status_code == 202


def test_queue_full_is_429(api, client, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(api, "MAX_PENDING_UPLOADS", 2)
    monkeypatch.setattr(api, "ingest_pdf", blocking_ingest(release))

    try:
        assert upload(client, name="a.pdf").status_code == 202
        assert upload(client, name="b.pdf").status_code == 202
        assert upload(client, name="c.pdf").status_code == 429
    finally:
        release.set()


def test_unknown_job_is_404(client):
    assert client.get("/upload/does-not-exist").status_code == 404


def test_finished_jobs_expire(api, client, monkeypatch):
    monkeypatch.setattr(api, "ingest_pdf", ok_ingest)
    old = upload(client, name="old.pdf").json()["job_id"]
    wait_for(client, old)
    api._jobs[old]["finished_at"] -= api.UPLOAD_JOB_TTL_SECONDS + 1

    upload(client, name="new.pdf")

    assert client.get(f"/upload/{old}").status_code == 404


def test_old_finished_jobs_are_dropped_when_too_many_are_kept(api, client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_JOBS_KEPT", 2)
    monkeypatch.setattr(api, "ingest_pdf", ok_ingest)

    ids = []
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        job_id = upload(client, name=name).json()["job_id"]
        wait_for(client, job_id)
        ids.append(job_id)
    upload(client, name="d.pdf")

    assert client.get(f"/upload/{ids[0]}").status_code == 404
    assert client.get(f"/upload/{ids[2]}").status_code == 200


def test_upload_without_file_is_422(client):
    assert client.post("/upload").status_code == 422


def test_upload_endpoint_is_sync(api):
    import inspect

    assert not inspect.iscoroutinefunction(api.handle_upload)


def test_delete_document_calls_delete_with_source(api, client, monkeypatch):
    delete = MagicMock()
    monkeypatch.setattr(api, "delete_document", delete)

    response = client.delete("/documents", params={"source": "policy.pdf"})

    assert response.status_code == 200
    delete.assert_called_once_with("policy.pdf")


def test_delete_document_handles_url_source(api, client, monkeypatch):
    delete = MagicMock()
    monkeypatch.setattr(api, "delete_document", delete)

    client.delete("/documents", params={"source": "https://example.com/a?b=1"})

    delete.assert_called_once_with("https://example.com/a?b=1")


def test_delete_document_requires_source(client):
    assert client.delete("/documents").status_code == 422
    assert client.delete("/documents", params={"source": ""}).status_code == 422


def test_delete_document_unexpected_error_is_generic_500(api, client, monkeypatch):
    monkeypatch.setattr(api, "delete_document", MagicMock(side_effect=RuntimeError("secret")))

    response = client.delete("/documents", params={"source": "a.pdf"})

    assert response.status_code == 500
    assert "secret" not in response.text


def test_stats_lists_sources_with_types(api, client, monkeypatch):
    docs = [
        {"source": "https://a.com", "source_type": "url"},
        {"source": "policy.pdf", "source_type": "pdf"},
    ]
    monkeypatch.setattr(api.VectorStoreManager, "list_documents", classmethod(lambda cls: docs))
    monkeypatch.setattr(api.VectorStoreManager, "count", classmethod(lambda cls: 7))

    body = client.get("/stats").json()

    assert body == {
        "chunks": 7,
        "sources": ["https://a.com", "policy.pdf"],
        "documents": docs,
    }


# ---- CORS: the React frontend runs on another address and must be allowed to call the API ----------------

def test_allowed_frontend_origin_gets_cors_headers(client):
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_preflight_for_a_delete_request_is_answered(client):
    response = client.options(
        "/documents?source=x",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "DELETE"},
    )
    assert response.status_code == 200
    assert "DELETE" in response.headers["access-control-allow-methods"]


def test_other_websites_get_no_cors_permission(client):
    response = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_extra_origins_come_from_the_setting(monkeypatch):
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", " https://my-app.vercel.app/ , http://localhost:5173 ,")
    import importlib
    import app.config as config
    importlib.reload(config)
    assert config.CORS_ALLOW_ORIGINS == ["https://my-app.vercel.app", "http://localhost:5173"]
    monkeypatch.delenv("CORS_ALLOW_ORIGINS")
    importlib.reload(config)
