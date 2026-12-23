import hashlib
import io
import re
from collections import Counter

from langchain_core.documents import Document
from pypdf import PdfReader

from app.config import MAX_PDF_PAGES, MAX_UPLOAD_BYTES

# Bump when extraction or cleaning changes what text a PDF produces; it is part
# of the ingest config hash, so changed output re-ingests instead of skipping.
# 2: ligatures expanded, printed running headers removed, kerning-split words repaired.
PDF_LOADER_VERSION = "2"

# A page with fewer cleaned characters than this is treated as having no text
# (blank, image-only / scanned, or nothing but a header and footer).
MIN_PAGE_CHARS = 20

# Header/footer detection only makes sense with enough pages to compare.
HEADER_FOOTER_MIN_PAGES = 4
HEADER_FOOTER_LINES = 2
HEADER_FOOTER_PAGE_FRACTION = 0.5

# Running headers that carry the printed page number ("132 6 Scoring ..." / "6.4 Variant tf-idf ... 131").
# The number equals the PDF page minus a constant; that constant is found from the document itself.
RUNNING_HEADER_EDGE_LINES = 2
RUNNING_HEADER_MIN_PAGE_FRACTION = 0.2

# Kerned fonts make extraction insert a space after a first capital ("T able") or inside a word ("belo w").
# A split is repaired only when the joined word occurs in the document itself (so "T is", a variable, stays).
SPLIT_CAPITALS = "TVWYF"
SPLIT_MIN_FRAGMENT_LETTERS = 3
SPLIT_MAX_TAIL_LETTERS = 3
SPLIT_MIN_JOINED_COUNT = 3
SPLIT_MAX_FRAGMENT_COUNT = 2
# Short real words that must never be glued onto the word before them.
_NEVER_A_TAIL = frozenset(
    "a an and are as at be but by can do for had has her him his if in is it its me my no nor not of on or our "
    "she so the to up us was we who why yet you".split()
)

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
_LIGATURES = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\ufb05": "st", "\ufb06": "st",
})
_HEADER_NUMBER_FIRST = re.compile(r"^(\d{1,4}) (?=\S)")
_HEADER_NUMBER_LAST = re.compile(r"(?<=\D) (\d{1,4})$")
_WORD = re.compile(r"[A-Za-z]+")
_SPLIT_CAPITAL = re.compile(rf"\b([{SPLIT_CAPITALS}]) ([a-z]{{2,}})\b")
_SPLIT_TAIL = re.compile(
    rf"\b([a-z]{{{SPLIT_MIN_FRAGMENT_LETTERS},}}) ([a-z]{{1,{SPLIT_MAX_TAIL_LETTERS}}})\b(?=[\s.,;:)\]]|$)"
)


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
            text = text.translate(_LIGATURES)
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
    def _header_offset_candidates(lines: list[str]):
        """(line index, printed page number) for edge lines that start or end with a page number
        next to some text, e.g. '132 6 Scoring ...' or '6.4 Variant tf-idf functions 131'."""
        edge = list(range(min(RUNNING_HEADER_EDGE_LINES, len(lines))))
        edge += [i for i in range(max(0, len(lines) - RUNNING_HEADER_EDGE_LINES), len(lines)) if i not in edge]
        found = []
        for i in edge:
            line = lines[i]
            if not re.search(r"[A-Za-z]", line):
                continue
            for pattern in (_HEADER_NUMBER_FIRST, _HEADER_NUMBER_LAST):
                match = pattern.search(line)
                if match:
                    found.append((i, int(match.group(1))))
        return found

    @staticmethod
    def _remove_running_headers(pages: list[list[str]]) -> list[list[str]]:
        """Drops lines like '132 6 Scoring, term weighting ...' that book PDFs print on every page.
        Their number is the PDF page minus a constant; the line is dropped only when that constant
        matches the one most pages agree on, so an ordinary line that ends with a number is kept."""
        text_pages = sum(1 for lines in pages if lines)
        if len(pages) < HEADER_FOOTER_MIN_PAGES or not text_pages:
            return pages
        candidates = [PDFDocumentLoader._header_offset_candidates(lines) for lines in pages]
        votes = Counter()
        for page_number, found in enumerate(candidates, start=1):
            votes.update({page_number - number for _i, number in found})
        if not votes:
            return pages
        offset, support = votes.most_common(1)[0]
        if support < max(HEADER_FOOTER_MIN_PAGES, text_pages * RUNNING_HEADER_MIN_PAGE_FRACTION):
            return pages

        cleaned = []
        for page_number, (lines, found) in enumerate(zip(pages, candidates), start=1):
            drop = {i for i, number in found if page_number - number == offset}
            cleaned.append([line for i, line in enumerate(lines) if i not in drop])
        return cleaned

    @staticmethod
    def _repair_split_words(texts: list[str]) -> list[str]:
        """Joins words that the PDF's kerning split in two, using the document's own words as the
        dictionary: 'T able' -> 'Table', 'belo w' -> 'below'."""
        counts = Counter(_WORD.findall("\n".join(texts)))

        def join_capital(match):
            joined = match.group(1) + match.group(2)
            return joined if counts[joined] >= 1 else match.group(0)

        def join_tail(match):
            head, tail = match.groups()
            if tail in _NEVER_A_TAIL:
                return match.group(0)
            if counts[head + tail] >= SPLIT_MIN_JOINED_COUNT and counts[head] <= SPLIT_MAX_FRAGMENT_COUNT:
                return head + tail
            return match.group(0)

        return [_SPLIT_TAIL.sub(join_tail, _SPLIT_CAPITAL.sub(join_capital, text)) for text in texts]

    @staticmethod
    def _clean_pages(pages: list[list[str]]) -> list[str]:
        # Page-number lines go first so they cannot occupy an "edge" slot and
        # hide a real header or footer next to them.
        pages = [
            [line for line in lines if not _PAGE_NUMBER_LINE.match(line)]
            for lines in pages
        ]
        repeated = PDFDocumentLoader._find_repeated_edges(pages)
        pages = [
            [line for line in lines if PDFDocumentLoader._line_key(line) not in repeated]
            for lines in pages
        ]
        pages = PDFDocumentLoader._remove_running_headers(pages)

        cleaned = []
        for lines in pages:
            text = _HYPHEN_LINE_BREAK.sub("", "\n".join(lines))
            cleaned.append(_WHITESPACE.sub(" ", text).strip())
        return PDFDocumentLoader._repair_split_words(cleaned)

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
