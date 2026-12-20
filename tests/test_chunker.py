from langchain_core.documents import Document

from app.ingestion import chunker

URL = "https://example.com/page"
HEADER = f"Document: {URL}\n\n"
TEXT = " ".join(f"word{i}" for i in range(400))


def split():
    return chunker.DocumentChunker.split_documents([Document(page_content=TEXT, metadata={"source": URL})])


def test_header_is_on_by_default_and_not_counted_in_chunk_size():
    chunks = split()

    assert len(chunks) > 1
    assert all(c.page_content.startswith(HEADER) for c in chunks)
    assert all(len(c.page_content) - len(HEADER) <= chunker.CHUNK_SIZE for c in chunks)


def test_header_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(chunker, "CONTEXT_HEADER_ENABLED", False)

    assert all(c.page_content in TEXT for c in split())


def test_chunk_size_is_read_at_call_time(monkeypatch):
    default_count = len(split())
    monkeypatch.setattr(chunker, "CHUNK_SIZE", 100)
    monkeypatch.setattr(chunker, "CHUNK_OVERLAP", 20)

    assert len(split()) > default_count
