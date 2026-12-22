import hashlib
import io
import re
from collections import Counter

from langchain_core.documents import Document
from pypdf import PdfReader

from app.config import MAX_PDF_PAGES, MAX_UPLOAD_BYTES

# Bump when extraction or cleaning changes what text a PDF produces; it is part
# of the ingest config hash, so changed output re-ingests instead of skipping.
PDF_LOADER_VERSION = "1"

# A page with fewer cleaned characters than this is treated as having no text
# (blank, image-only / scanned, or nothing but a header and footer).
MIN_PAGE_CHARS = 20

# Header/footer detection only makes sense with enough pages to compare.
HEADER_FOOTER_MIN_PAGES = 4
HEADER_FOOTER_LINES = 2
HEADER_FOOTER_PAGE_FRACTION = 0.5

MAX_FILENAME_CHARS = 120
DEFAULT_FILENAME = "uploaded.pdf"

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_PAGE_NUMBER_LINE = re.compile(
    r"^[\W_]*(?:page\s+)?\d{1,5}(?:\s*(?:of|/)\s*\d{1,5})?[\W_]*$",
    re.IGNORECASE,
)
_HYPHEN_LINE_BREAK = re.compile(r"(?<=[A-Za-z])-[ \t]*\r?\n[ \t]*(?=[a-z])")
_WHITESPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")


class PDFDocumentLoader:

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Makes a client-supplied filename safe to display. The result is never
        used as a path: this drops any directory parts and control characters
        and caps the length."""
        name = _CONTROL_CHARS.sub("", filename or "")
        name = re.split(r"[\\/]", name)[-1]
        name = _WHITESPACE.sub(" ", name).strip().strip(".")
        if not name:
            return DEFAULT_FILENAME
        if len(name) > MAX_FILENAME_CHARS:
            name = name[:MAX_FILENAME_CHARS]
        return name

    @staticmethod
    def _check_size(file_bytes: bytes) -> None:
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"This file is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."
            )

    @staticmethod
    def validate(file_bytes: bytes) -> None:
        """Cheap upfront checks (size, PDF header, encryption, page count)
        without extracting any text. Raises the same ValueErrors as load_pdf."""
        PDFDocumentLoader._check_size(file_bytes)
        PDFDocumentLoader._open(file_bytes)

    @staticmethod
    def _open(file_bytes: bytes) -> PdfReader:
        """Validates the upload and returns a readable (decrypted) reader.
        Works entirely in memory; nothing is written to disk."""
        if not file_bytes.startswith(b"%PDF-"):
            raise ValueError("This file is not a PDF (it does not start with a PDF header).")

        try:
            reader = PdfReader(io.BytesIO(file_bytes))

            # decrypt() returns 0 when the password is wrong.
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError(
                    "This PDF is password-protected. Remove the password and upload it again."
                )

            page_count = len(reader.pages)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(
                f"This PDF could not be read ({type(e).__name__}). It may be corrupted "
                "or use an unsupported encryption method."
            ) from e

        if page_count > MAX_PDF_PAGES:
            raise ValueError(
                f"This PDF has {page_count} pages; the limit is {MAX_PDF_PAGES}."
            )
        return reader

    @staticmethod
    def _extract_page_lines(reader: PdfReader) -> list[list[str]]:
        """Raw text of every page as a list of whitespace-normalised, non-empty
        lines. A page that fails to extract is treated as empty."""
        pages = []
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page must not sink the file
                text = ""
            lines = [_WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
            pages.append([line for line in lines if line])
        return pages

    @staticmethod
    def _line_key(line: str) -> str:
        # Digits collapse so "Report - 3" and "Report - 4" count as one header.
        return _DIGITS.sub("#", line)

    @staticmethod
    def _find_repeated_edges(pages: list[list[str]]) -> set:
        """Keys of lines that sit in the first or last two lines of more than
        half of the pages."""
        text_pages = [lines for lines in pages if lines]
        if len(pages) < HEADER_FOOTER_MIN_PAGES or not text_pages:
            return set()

        counts: Counter = Counter()
        for lines in text_pages:
            edges = lines[:HEADER_FOOTER_LINES] + lines[-HEADER_FOOTER_LINES:]
            counts.update({PDFDocumentLoader._line_key(line) for line in edges})

        threshold = len(text_pages) * HEADER_FOOTER_PAGE_FRACTION
        return {key for key, n in counts.items() if n > threshold}

    @staticmethod
    def _clean_pages(pages: list[list[str]]) -> list[str]:
        # Page-number lines go first so they cannot occupy an "edge" slot and
        # hide a real header or footer next to them.
        pages = [
            [line for line in lines if not _PAGE_NUMBER_LINE.match(line)]
            for lines in pages
        ]
        repeated = PDFDocumentLoader._find_repeated_edges(pages)

        cleaned = []
        for lines in pages:
            kept = [
                line for line in lines
                if PDFDocumentLoader._line_key(line) not in repeated
            ]
            text = _HYPHEN_LINE_BREAK.sub("", "\n".join(kept))
            cleaned.append(_WHITESPACE.sub(" ", text).strip())
        return cleaned

    @staticmethod
    def load_pdf(file_bytes: bytes, filename: str) -> list[Document]:
        """Returns one Document per non-empty page. Raises ValueError with a
        user-readable message when the file is rejected."""
        PDFDocumentLoader._check_size(file_bytes)

        reader = PDFDocumentLoader._open(file_bytes)

        source = PDFDocumentLoader.sanitize_filename(filename)
        doc_id = hashlib.sha256(file_bytes).hexdigest()

        page_texts = PDFDocumentLoader._clean_pages(
            PDFDocumentLoader._extract_page_lines(reader)
        )

        documents = [
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "source_type": "pdf",
                    "page": page_number,
                    "doc_id": doc_id,
                },
            )
            for page_number, text in enumerate(page_texts, start=1)
            if len(text) >= MIN_PAGE_CHARS
        ]

        if not documents:
            raise ValueError(
                "This PDF has no extractable text (it may be scanned). OCR is not supported."
            )
        return documents
