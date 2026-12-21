import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

STUBBED = {
    "app.llm.llm_provider": "get_llm",
    "app.generation.generator": "ResponseGenerator",
    "app.memory.conversation_memory": "ConversationMemory",
}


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

    for name in ("app.main", "api.main_api"):
        sys.modules.pop(name, None)


@pytest.fixture
def client(api):
    return TestClient(api.app, raise_server_exceptions=False)


def upload(client, data=b"%PDF-1.4 fake", name="policy.pdf", content_type="application/pdf"):
    return client.post("/upload", files={"file": (name, data, content_type)})


def test_upload_success_returns_ingest_result(api, client, monkeypatch):
    seen = {}

    def fake_ingest_pdf(file_bytes, filename):
        seen["args"] = (file_bytes, filename)
        return {"ingested": ["policy.pdf"], "failed": [], "chunks": 4}

    monkeypatch.setattr(api, "ingest_pdf", fake_ingest_pdf)

    response = upload(client, b"%PDF-1.4 hello")

    assert response.status_code == 200
    assert response.json() == {"ingested": ["policy.pdf"], "failed": [], "chunks": 4}
    assert seen["args"] == (b"%PDF-1.4 hello", "policy.pdf")


def test_upload_over_limit_is_413_and_never_ingested(api, client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100_000)
    monkeypatch.setattr(api, "ingest_pdf", MagicMock())

    response = upload(client, b"%PDF-" + b"0" * 100_000)

    assert response.status_code == 413
    api.ingest_pdf.assert_not_called()


def test_upload_exactly_at_limit_is_accepted(api, client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100_000)
    monkeypatch.setattr(
        api, "ingest_pdf", lambda b, n: {"ingested": [n], "failed": [], "chunks": 1}
    )

    assert upload(client, b"%PDF-" + b"0" * (100_000 - 5)).status_code == 200


def test_not_a_pdf_rejected_by_loader_despite_pdf_content_type_and_extension(api, client, monkeypatch):
    # Real ingest_pdf: the loader rejects on magic bytes before anything is stored.
    monkeypatch.setattr(api.VectorStoreManager, "upsert_chunks", MagicMock())

    response = upload(client, b"<html>not a pdf</html>", name="fake.pdf", content_type="application/pdf")

    assert response.status_code == 422
    assert "not a PDF" in response.json()["detail"]
    api.VectorStoreManager.upsert_chunks.assert_not_called()


def test_a_real_pdf_sent_with_wrong_name_and_type_is_not_rejected_for_them(api, client, monkeypatch):
    monkeypatch.setattr(
        api, "ingest_pdf", lambda b, n: {"ingested": [n], "failed": [], "chunks": 1}
    )

    response = upload(client, b"%PDF-1.4 x", name="notes.txt", content_type="text/plain")

    assert response.status_code == 200


def test_value_error_from_ingest_is_400_with_message(api, client, monkeypatch):
    def boom(b, n):
        raise ValueError("QDRANT_URL and QDRANT_API_KEY are not set.")

    monkeypatch.setattr(api, "ingest_pdf", boom)

    response = upload(client)

    assert response.status_code == 400
    assert response.json()["detail"] == "QDRANT_URL and QDRANT_API_KEY are not set."


def test_unexpected_error_is_500_with_generic_message(api, client, monkeypatch):
    def boom(b, n):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(api, "ingest_pdf", boom)

    response = upload(client)

    assert response.status_code == 500
    assert "secret internal detail" not in response.text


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
