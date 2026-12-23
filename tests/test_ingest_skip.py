import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest
from fpdf import FPDF
from qdrant_client import QdrantClient

from app.vectordb.vector_store import VectorStoreManager as V
from tests.test_vector_store import FakeDense, FakeSparse, stored

STUBBED = {
    "app.llm.llm_provider": "get_llm",
    "app.generation.generator": "ResponseGenerator",
    "app.memory.conversation_memory": "ConversationMemory",
}


def make_pdf(*page_texts):
    pdf = FPDF()
    pdf.set_font("helvetica", size=11)
    for text in page_texts:
        pdf.add_page()
        pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


DOC_V1 = make_pdf(
    "Information retrieval is finding material of an unstructured nature that satisfies an information need.",
    "An inverted index maps each term to the list of documents that contain it.",
)
DOC_V2 = make_pdf(
    "A completely different document about ranking functions and probabilistic models of relevance.",
)


@pytest.fixture
def main(monkeypatch):
    for name, attr in STUBBED.items():
        module = types.ModuleType(name)
        setattr(module, attr, MagicMock())
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules.pop("app.main", None)

    client = QdrantClient(":memory:")
    monkeypatch.setattr(V, "_client", client)
    monkeypatch.setattr(V, "_dense_model", FakeDense())
    monkeypatch.setattr(V, "_sparse_model", FakeSparse())

    module = importlib.import_module("app.main")
    module.client = client
    yield module
    sys.modules.pop("app.main", None)


def test_first_ingest_stores_doc_id_and_config_hash_in_the_payload(main):
    result = main.ingest_pdf(DOC_V1, "book.pdf")

    assert result["ingested"] == ["book.pdf"] and "skipped" not in result
    rows = stored(main.client)
    assert {r["ingest_config_hash"] for r in rows} == {main.ingest_config_hash()}
    assert len({r["doc_id"] for r in rows}) == 1 and rows[0]["source_type"] == "pdf"


def test_same_file_same_config_is_skipped_without_embedding(main):
    first = main.ingest_pdf(DOC_V1, "book.pdf")
    dense = V._dense_model
    calls_after_first = dense.calls
    before = stored(main.client)

    second = main.ingest_pdf(DOC_V1, "book.pdf")

    assert second["skipped"] is True and second["message"] == "skipped: already ingested"
    assert second["ingested"] == ["book.pdf"] and second["failed"] == []
    assert second["chunks"] == first["chunks"] == len(before)
    assert dense.calls == calls_after_first               # no embedding at all
    assert stored(main.client) == before                   # nothing rewritten


def test_skip_reports_progress_checking_only(main):
    main.ingest_pdf(DOC_V1, "book.pdf")
    stages = []

    main.ingest_pdf(DOC_V1, "book.pdf", progress=lambda s, d, t: stages.append(s))

    assert stages == ["checking"]


def test_force_bypasses_the_skip_and_reingests(main):
    main.ingest_pdf(DOC_V1, "book.pdf")
    dense = V._dense_model
    calls = dense.calls

    result = main.ingest_pdf(DOC_V1, "book.pdf", force=True)

    assert "skipped" not in result and result["chunks"] > 0
    assert dense.calls > calls
    assert len(stored(main.client)) == result["chunks"]    # replaced, not duplicated


def test_same_filename_different_content_is_replaced_and_logged(main, monkeypatch):
    messages = []
    monkeypatch.setattr(main.logger, "info", messages.append)
    main.ingest_pdf(DOC_V1, "book.pdf")

    result = main.ingest_pdf(DOC_V2, "book.pdf")

    assert "skipped" not in result
    texts = " ".join(r["text"] for r in stored(main.client))
    assert "ranking functions" in texts and "inverted index" not in texts
    assert any("different content" in m for m in messages)


def test_different_filename_same_content_is_not_skipped(main):
    main.ingest_pdf(DOC_V1, "a.pdf")

    result = main.ingest_pdf(DOC_V1, "b.pdf")

    assert "skipped" not in result
    assert {r["source"] for r in stored(main.client)} == {"a.pdf", "b.pdf"}


@pytest.mark.parametrize("name, changed", [
    ("CHUNK_SIZE", 400),
    ("CHUNK_OVERLAP", 50),
    ("CONTEXT_HEADER_VERSION", "source-page-v2"),
    ("EMBEDDING_MODEL", "BAAI/bge-base-en"),
    ("EMBEDDING_BACKEND", "torch"),
    ("PDF_LOADER_VERSION", "99"),
])
def test_each_config_input_changes_the_hash_and_invalidates_the_skip(main, monkeypatch, name, changed):
    main.ingest_pdf(DOC_V1, "book.pdf")
    original = main.ingest_config_hash()
    assert main.ingest_pdf(DOC_V1, "book.pdf")["skipped"] is True

    monkeypatch.setattr(main, name, changed)

    assert main.ingest_config_hash() != original
    result = main.ingest_pdf(DOC_V1, "book.pdf")
    assert "skipped" not in result
    assert {r["ingest_config_hash"] for r in stored(main.client)} == {main.ingest_config_hash()}
    assert main.ingest_pdf(DOC_V1, "book.pdf")["skipped"] is True     # skipped again under the new config


def test_config_hash_is_stable(main):
    assert main.ingest_config_hash() == main.ingest_config_hash()


def test_documents_ingested_before_the_skip_rule_are_reingested_once(main):
    main.ingest_pdf(DOC_V1, "book.pdf")
    # Strip the hash to mimic a point written by the previous version.
    ids = [p.id for p in main.client.scroll("advanced_rag", limit=100)[0]]
    main.client.delete_payload("advanced_rag", keys=["ingest_config_hash"], points=ids)

    result = main.ingest_pdf(DOC_V1, "book.pdf")

    assert "skipped" not in result
    assert main.ingest_pdf(DOC_V1, "book.pdf")["skipped"] is True


def test_rejected_file_is_still_reported_as_failed(main):
    result = main.ingest_pdf(b"%PDF-1.4 garbage", "bad.pdf")

    assert result["ingested"] == [] and result["failed"][0]["source"] == "bad.pdf"
    assert result["chunks"] == 0


def test_force_on_a_new_file_just_ingests(main):
    result = main.ingest_pdf(DOC_V1, "new.pdf", force=True)

    assert result["chunks"] > 0 and "skipped" not in result
