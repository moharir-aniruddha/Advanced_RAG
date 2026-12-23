import hashlib
import io

import pytest
from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

from app.ingestion import pdf_loader
from app.ingestion.pdf_loader import PDFDocumentLoader


def make_pdf(pages):
    """pages: list of pages, each a list of text lines (empty list = blank page)."""
    pdf = FPDF()
    pdf.set_font("helvetica", size=11)
    for lines in pages:
        pdf.add_page()
        for line in lines:
            pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def encrypt(pdf_bytes, user_password):
    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(pdf_bytes)).pages:
        writer.add_page(page)
    writer.encrypt(user_password=user_password, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def body(n):
    return f"This sentence is the body text of the {WORDS[n]} page."


def test_one_document_per_page_with_metadata():
    data = make_pdf([[body(1)], [body(2)], [body(3)]])

    docs = PDFDocumentLoader.load_pdf(data, "report.pdf")

    assert len(docs) == 3
    for i, doc in enumerate(docs, start=1):
        assert doc.metadata == {
            "source": "report.pdf",
            "source_type": "pdf",
            "page": i,
            "doc_id": hashlib.sha256(data).hexdigest(),
        }
        assert WORDS[i] in doc.page_content


def test_blank_page_skipped_but_page_numbers_stay_true():
    data = make_pdf([[body(1)], [], [body(3)]])

    docs = PDFDocumentLoader.load_pdf(data, "a.pdf")

    assert [d.metadata["page"] for d in docs] == [1, 3]


def test_hyphenated_line_break_joined_and_whitespace_normalised():
    data = make_pdf([["The inter-", "national   agreement  was signed", "by well-known parties."]])

    text = PDFDocumentLoader.load_pdf(data, "a.pdf")[0].page_content

    assert "international agreement was signed by well-known parties." in text
    assert "  " not in text and "\n" not in text


def test_page_number_only_lines_removed():
    data = make_pdf([[body(1), "1"], ["Page 2", body(2)], [body(3), "- 3 -"]])

    docs = PDFDocumentLoader.load_pdf(data, "a.pdf")

    assert [d.page_content for d in docs] == [body(n) for n in (1, 2, 3)]


def test_repeated_header_and_footer_removed_when_four_pages():
    pages = [["ACME Confidential Report", body(n), f"Unique middle {n}", "(c) ACME Corp"]
             for n in range(1, 5)]

    docs = PDFDocumentLoader.load_pdf(make_pdf(pages), "a.pdf")

    assert len(docs) == 4
    for doc in docs:
        assert "ACME" not in doc.page_content
        assert "body text" in doc.page_content


def test_header_with_changing_page_number_removed():
    pages = [[f"Annual Report - {n}", body(n), f"Distinct closing remark {n} here"]
             for n in range(1, 5)]

    docs = PDFDocumentLoader.load_pdf(make_pdf(pages), "a.pdf")

    assert all("Annual Report" not in d.page_content for d in docs)


def test_header_kept_when_fewer_than_four_pages():
    pages = [["ACME Confidential Report", body(n)] for n in range(1, 4)]

    docs = PDFDocumentLoader.load_pdf(make_pdf(pages), "a.pdf")

    assert all("ACME Confidential Report" in d.page_content for d in docs)


def test_line_on_half_or_fewer_pages_is_kept():
    pages = [["Shared heading", body(1)], ["Shared heading", body(2)],
             [body(3), "Other closing line three"], [body(4), "Other closing line four"]]

    docs = PDFDocumentLoader.load_pdf(make_pdf(pages), "a.pdf")

    assert "Shared heading" in docs[0].page_content


def test_no_text_pdf_rejected_as_scanned():
    with pytest.raises(ValueError, match="no extractable text.*OCR is not supported"):
        PDFDocumentLoader.load_pdf(make_pdf([[], [], []]), "scan.pdf")


def test_pdf_with_only_headers_and_page_numbers_rejected():
    pages = [["Same header", "Same footer", str(n)] for n in range(1, 6)]

    with pytest.raises(ValueError, match="no extractable text"):
        PDFDocumentLoader.load_pdf(make_pdf(pages), "a.pdf")


def test_not_a_pdf_rejected():
    with pytest.raises(ValueError, match="not a PDF"):
        PDFDocumentLoader.load_pdf(b"<html>hello</html>", "page.pdf")


def test_corrupt_pdf_rejected_with_value_error():
    with pytest.raises(ValueError, match="could not be read"):
        PDFDocumentLoader.load_pdf(b"%PDF-1.4\nthis is garbage", "bad.pdf")


def test_too_large_rejected():
    data = b"%PDF-" + b"0" * pdf_loader.MAX_UPLOAD_BYTES

    with pytest.raises(ValueError, match="larger than the 10 MB"):
        PDFDocumentLoader.load_pdf(data, "big.pdf")


def test_exactly_at_size_limit_is_not_rejected_for_size(monkeypatch):
    data = make_pdf([[body(1)]])
    monkeypatch.setattr(pdf_loader, "MAX_UPLOAD_BYTES", len(data))

    assert len(PDFDocumentLoader.load_pdf(data, "a.pdf")) == 1


def test_too_many_pages_rejected(monkeypatch):
    monkeypatch.setattr(pdf_loader, "MAX_PDF_PAGES", 3)
    data = make_pdf([[body(n)] for n in range(1, 5)])

    with pytest.raises(ValueError, match="4 pages; the limit is 3"):
        PDFDocumentLoader.load_pdf(data, "long.pdf")


def test_encrypted_with_empty_password_is_readable():
    data = encrypt(make_pdf([[body(1)]]), user_password="")

    docs = PDFDocumentLoader.load_pdf(data, "a.pdf")

    assert "body text" in docs[0].page_content


def test_encrypted_with_password_rejected():
    data = encrypt(make_pdf([[body(1)]]), user_password="secret")

    with pytest.raises(ValueError, match="password-protected"):
        PDFDocumentLoader.load_pdf(data, "a.pdf")


@pytest.mark.parametrize("raw, expected", [
    ("report.pdf", "report.pdf"),
    ("../../etc/passwd", "passwd"),
    ("C:\\Users\\bob\\secret.pdf", "secret.pdf"),
    ("/tmp/x/evil.pdf", "evil.pdf"),
    ("na\x00me\n\r\t.pdf", "name.pdf"),
    ("", "uploaded.pdf"),
    ("..", "uploaded.pdf"),
    ("dir/", "uploaded.pdf"),
])
def test_sanitize_filename(raw, expected):
    assert PDFDocumentLoader.sanitize_filename(raw) == expected


def test_sanitize_filename_caps_length():
    assert len(PDFDocumentLoader.sanitize_filename("a" * 1000 + ".pdf")) <= 120


def test_source_metadata_uses_sanitised_filename():
    docs = PDFDocumentLoader.load_pdf(make_pdf([[body(1)]]), "../../evil\x00.pdf")

    assert docs[0].metadata["source"] == "evil.pdf"


def test_nothing_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    PDFDocumentLoader.load_pdf(make_pdf([[body(1)]]), "report.pdf")

    assert list(tmp_path.iterdir()) == []


# ---- loader v2: ligatures, running headers with a printed page number, kerning-split words ----------------

class _FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class _FakeReader:
    def __init__(self, texts):
        self.pages = [_FakePage(t) for t in texts]


def test_ligatures_are_expanded_so_search_words_match():
    lines = PDFDocumentLoader._extract_page_lines(_FakeReader(["The \ufb01rst \ufb02ow of e\ufb03cient o\ufb04ine \ufb00 \ufb05 \ufb06"]))
    assert lines == [["The first flow of efficient offline ff st st"]]


def distinct(n):
    """A word that differs between pages by letters (digits would be collapsed by the header detector)."""
    return "".join(chr(97 + int(d)) for d in str(n)) + "ify"


def body_page(n, middle):
    """Five lines: two distinct opening lines, the interesting middle line, two distinct closing lines."""
    return [f"Opening {distinct(n)} alpha", f"Second {distinct(n)} beta", middle, f"Closing {distinct(n)} gamma", f"Last {distinct(n)} delta"]


def book_pages(count=30, front=10):
    """Front matter without headers, then pages like a printed book: even pages 'N C Title',
    odd pages 'S.s Section N', where N is the PDF page minus `front`."""
    pages = [body_page(n, f"Front {distinct(n)} matter.") for n in range(1, front + 1)]
    for pdf_page in range(front + 1, front + count + 1):
        printed = pdf_page - front
        header = (f"{printed} 3 Indexing and search" if pdf_page % 2 == 0 else f"3.{pdf_page % 7} Section title {printed}")
        pages.append([header, *body_page(pdf_page, f"Middle {distinct(pdf_page)} text.")])
    return pages


def test_running_header_with_the_printed_page_number_is_removed():
    cleaned = PDFDocumentLoader._clean_pages(book_pages())
    assert all(text.startswith("Opening") for text in cleaned)
    assert "Indexing and search" not in " ".join(cleaned) and "Section title" not in " ".join(cleaned)


def test_line_ending_in_a_number_is_kept_when_it_does_not_match_the_page_offset():
    pages = book_pages()
    pages[24] = ["Costs rose in the year 2009", *body_page(25, "Middle text.")]
    cleaned = PDFDocumentLoader._clean_pages(pages)
    assert cleaned[24].startswith("Costs rose in the year 2009")
    assert cleaned[23].startswith("Opening")


def test_no_header_removed_without_a_consistent_page_offset():
    pages = [[f"Chapter {distinct(n)} notes {n * 13}", *body_page(n, "Middle text.")] for n in range(1, 21)]
    assert all(t.startswith("Chapter") for t in PDFDocumentLoader._clean_pages(pages))


def test_kerning_split_words_are_joined_using_the_documents_own_words():
    pages = [body_page(n, "The Table lists a result in each Table here and the Table below") for n in range(1, 4)]
    pages.append(body_page(4, "T able 1 shows the answer, so belo w it we look at below and below and below. "
                              "Also T is a variable and T he end"))
    text = PDFDocumentLoader._clean_pages(pages)[3]
    assert "Table 1 shows" in text and "so below it" in text
    assert "T is a variable" in text            # 'Tis' does not occur in the document: left alone
    assert "The end" in text                    # 'The' occurs in the document: joined


def test_split_repair_never_glues_real_short_words():
    middle = "run it to see an end of the cat in it, and run it to see an end"
    pages = [body_page(n, middle) for n in range(1, 5)]
    assert middle in PDFDocumentLoader._clean_pages(pages)[0]


def test_rare_fragment_is_only_joined_when_it_is_rare_and_the_joined_word_is_common():
    pages = [body_page(n, "We rank each document, then rank again, and rank the final list.") for n in range(1, 4)]
    pages.append(body_page(4, "Please rank them. Also ran k them, ran km zz."))
    text = PDFDocumentLoader._clean_pages(pages)[3]
    assert "Also rank them" in text   # 'ran' is rare (1 use), 'rank' is common (4 uses)
    assert "ran km zz" in text         # 'rankm' is not a word of the document
