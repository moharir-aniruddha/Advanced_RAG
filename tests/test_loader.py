import pytest

from app.ingestion import loader
from app.ingestion.loader import WebDocumentLoader

SENTENCE = "Shivaji was born at Shivneri fort and later founded an independent kingdom. "
PAGE = f"""<html><head><title>T</title><style>.x{{}}</style></head><body>
<nav><ul><li><a href="/a">Products menu</a></li><li><a href="/b">Pricing menu</a></li></ul></nav>
<main><article><h1>Early life</h1><p>{SENTENCE * 8}</p><p>His coronation was held at Raigad.</p></article></main>
<footer><p>Cookie preferences and legal footer</p></footer>
<script>var secret = 1;</script></body></html>""".encode()


def test_keeps_main_content_and_drops_page_chrome():
    text = WebDocumentLoader.extract_text(PAGE)

    assert "born at Shivneri fort" in text
    assert "coronation was held at Raigad" in text
    for chrome in ("Products menu", "Pricing menu", "legal footer", "secret"):
        assert chrome not in text


def test_falls_back_to_page_text_without_chrome(monkeypatch):
    monkeypatch.setattr(loader.trafilatura, "extract", lambda *a, **k: None)

    text = WebDocumentLoader.extract_text(PAGE)

    assert "born at Shivneri fort" in text
    for chrome in ("Products menu", "legal footer", "secret"):
        assert chrome not in text


def test_load_url_returns_a_document_with_its_source(monkeypatch):
    monkeypatch.setattr(WebDocumentLoader, "_fetch", lambda url: None)
    monkeypatch.setattr(WebDocumentLoader, "_read_capped", lambda response: PAGE)

    docs, reason = WebDocumentLoader.load_url("https://example.com")

    assert reason is None
    assert docs[0].metadata == {"source": "https://example.com"}


def test_load_url_reports_a_page_without_text(monkeypatch):
    monkeypatch.setattr(WebDocumentLoader, "_fetch", lambda url: None)
    monkeypatch.setattr(WebDocumentLoader, "_read_capped", lambda response: b"<html></html>")

    docs, reason = WebDocumentLoader.load_url("https://example.com")

    assert docs == []
    assert "No extractable text" in reason


def article(*sections):
    body = "".join(
        f'<div class="mw-heading mw-heading2"><h2>{title}</h2></div><p>{text}</p>' for title, text in sections
    )
    return f"<html><body><main><article><p>{SENTENCE * 8}</p>{body}</article></main></body></html>".encode()


@pytest.mark.parametrize("fallback", [False, True])
def test_drops_closing_reference_sections(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(loader.trafilatura, "extract", lambda *a, **k: None)
    page = article(
        ("Legacy", "He is remembered for his navy."),
        ("See also", "List of Maratha dynasties."),
        ("References", '<ol class="references"><li>Sarkar, Jadunath (1920).</li></ol>'),
        ("External links", "Quotations at Wikiquote."),
    )

    text = WebDocumentLoader.extract_text(page)

    assert "remembered for his navy" in text
    for noise in ("See also", "Maratha dynasties", "Sarkar", "External links", "Wikiquote"):
        assert noise not in text


def test_keeps_a_notes_section_that_is_followed_by_content():
    page = article(("Notes", "Season the dish before serving."), ("Method", "Simmer gently for an hour."))

    text = WebDocumentLoader.extract_text(page)

    assert "Season the dish" in text
    assert "Simmer gently" in text


def test_keeps_lists_inside_table_cells():
    table = (
        "<table><tr><th>Spouse</th><td><div><ul><li><div>Sai Bhonsale</div></li>"
        "<li><div>Soyarabai</div></li></ul></div></td></tr></table>"
    )
    page = f"<html><body><main><article>{table}<p>{SENTENCE * 8}</p></article></main></body></html>".encode()

    text = WebDocumentLoader.extract_text(page)

    assert "Sai Bhonsale" in text
    assert "Soyarabai" in text


def wrap(body):
    return f"<html><body><main><article><p>{SENTENCE * 8}</p>{body}</article></main></body></html>".encode()


@pytest.mark.parametrize("fallback", [False, True])
def test_removes_inline_citation_markers(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(loader.trafilatura, "extract", lambda *a, **k: None)
    page = wrap(
        '<p>He was crowned in 1674.<sup class="reference"><a href="#n1">[1]</a></sup> '
        'The navy grew<sup class="noprint Inline-Template">[<i>citation needed</i>]</sup> quickly'
        '<sup class="mw-ref reference">[2]</sup><span class="mw-ref">[3]</span> afterwards.</p>'
        '<h2>Legacy<span class="mw-editsection">[<a href="#e">edit</a>]</span></h2><p>It endured.</p>'
    )

    text = " ".join(WebDocumentLoader.extract_text(page).split())

    assert "crowned in 1674. The navy grew quickly afterwards." in text
    assert "[" not in text
    assert "citation needed" not in text


def test_leaves_brackets_in_code_untouched():
    page = wrap("<pre><code>>>> squares = [1, 4, 9]\n>>> squares[0]\n1</code></pre>")

    text = WebDocumentLoader.extract_text(page)

    assert "squares = [1, 4, 9]" in text
    assert "squares[0]" in text
