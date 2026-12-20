import lxml.html
import requests
import trafilatura
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from typing import List, Optional, Tuple
from urllib.parse import urljoin

from app.config import MAX_PAGE_BYTES
from app.ingestion.url_validator import validate_url
from app.observability.logger import logger

MAX_REDIRECTS = 3
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}

# Sections of links and citations that close an article. They add retrieval
# noise and contain none of its content. Dropped only when they come last.
TRAILING_SECTIONS = {
    "bibliography", "citations", "external links", "further reading",
    "notes", "references", "see also", "sources", "works cited",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


class WebDocumentLoader:

    @staticmethod
    def _fetch(url: str) -> requests.Response:
        """Fetches a URL, validating the host before every request -- including
        after each redirect hop, since a redirect can point anywhere. Redirects
        are followed manually (instead of via requests' allow_redirects=True)
        so each hop gets validated before it's requested."""
        current_url = url

        for _ in range(MAX_REDIRECTS + 1):
            validate_url(current_url)

            response = requests.get(
                current_url,
                headers=HEADERS,
                timeout=15,
                stream=True,
                allow_redirects=False,
            )

            if response.status_code in REDIRECT_STATUS_CODES and "Location" in response.headers:
                location = response.headers["Location"]
                response.close()
                current_url = urljoin(current_url, location)
                continue

            response.raise_for_status()
            return response

        raise ValueError(f"Too many redirects (> {MAX_REDIRECTS}) while fetching '{url}'")

    @staticmethod
    def _read_capped(response: requests.Response) -> bytes:
        """Streams the response body, aborting once MAX_PAGE_BYTES is exceeded
        instead of buffering an unbounded amount of data in memory."""
        total = 0
        chunks = []
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_PAGE_BYTES:
                response.close()
                raise ValueError(
                    f"Page exceeded the {MAX_PAGE_BYTES}-byte limit while downloading '{response.url}'"
                )
            chunks.append(chunk)

        return b"".join(chunks)

    @staticmethod
    def _strip_reference_sections(tree):
        """Removes citation lists, and the run of TRAILING_SECTIONS at the end
        of the page, from a parsed HTML tree (in place)."""
        for element in tree.xpath(
            "//ol[contains(concat(' ', normalize-space(@class), ' '), ' references ')]"
            " | //div[contains(concat(' ', normalize-space(@class), ' '), ' reflist ')]"
        ):
            element.drop_tree()

        headings = tree.xpath("//h2[not(ancestor::nav or ancestor::header or ancestor::footer or ancestor::aside)]")
        for heading in reversed(headings):
            title = " ".join(heading.text_content().split()).lower().removesuffix("[edit]").strip()
            if title not in TRAILING_SECTIONS:
                break

            # MediaWiki wraps each heading in a <div class="mw-heading">.
            start = heading
            if "mw-heading" in (heading.getparent().get("class") or ""):
                start = heading.getparent()
            for element in [*start.itersiblings(), start]:
                element.getparent().remove(element)

    @staticmethod
    def _strip_citation_markers(tree):
        """Removes inline markers such as [5], [citation needed] or the [edit]
        links beside headings (in place).
        Left in, they look like the app's own [n] citations. Done on the HTML,
        not the text, so brackets in code like squares[0] are never touched."""
        has_class = "contains(concat(' ', normalize-space(@class), ' '), ' {} ')".format
        markers = " | ".join(
            f"//{tag}[{has_class(name)}]"
            for tag, name in (("sup", "reference"), ("sup", "noprint"), ("sup", "mw-ref"), ("span", "mw-ref"), ("span", "mw-editsection"))
        )
        for element in tree.xpath(markers):
            element.drop_tree()  # keeps the text that follows the element

    @staticmethod
    def _flatten_lists_in_cells(tree):
        """Turns a list inside a table cell into "a; b" text (in place).
        trafilatura otherwise loses such cells, e.g. rows of an infobox."""
        for cell in tree.xpath("//td[.//ul or .//ol][not(.//table)] | //th[.//ul or .//ol][not(.//table)]"):
            for hidden in cell.xpath(".//style | .//script"):
                hidden.drop_tree()
            for item in cell.xpath(".//li[following-sibling::li]"):
                item.tail = "; " + (item.tail or "")
            text = " ".join(cell.text_content().split())
            for child in list(cell):
                cell.remove(child)
            cell.text = text

    @staticmethod
    def extract_text(raw_bytes: bytes) -> str:
        """Main content of an HTML page, without menus, headers, footers or
        closing reference sections. Takes raw bytes so the encoding is detected from the page itself.

        If no main content is found, falls back to all visible text minus the
        obvious page chrome, so an unusual layout is not silently dropped."""
        tree = trafilatura.load_html(raw_bytes)
        if tree is None:
            return ""
        WebDocumentLoader._strip_reference_sections(tree)
        WebDocumentLoader._strip_citation_markers(tree)
        WebDocumentLoader._flatten_lists_in_cells(tree)
        cleaned = lxml.html.tostring(tree, encoding="utf-8")

        text = trafilatura.extract(
            tree,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        )
        if text and text.strip():
            return text.strip()

        logger.warning("Loader: no main content found, falling back to full page text.")
        soup = BeautifulSoup(cleaned, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.extract()
        return soup.get_text(separator=" ", strip=True)

    @staticmethod
    def load_url(url: str) -> Tuple[List[Document], Optional[str]]:
        """Returns (documents, failure_reason). failure_reason is None on success,
        otherwise a human-readable string explaining why the URL was skipped."""
        try:
            response = WebDocumentLoader._fetch(url)
            raw_bytes = WebDocumentLoader._read_capped(response)

            text = WebDocumentLoader.extract_text(raw_bytes)
            if not text:
                return [], f"No extractable text content found at '{url}'"

            return [
                Document(
                    page_content=text,
                    metadata={"source": url}  # Metadata is crucial for cross-document Q&A
                )
            ], None
        except Exception as e:
            print(f"\nLoader Error for {url}: {e}")
            return [], str(e)

    @staticmethod
    def load_multiple_urls(urls: List[str]):
        """Processes a list of URLs and aggregates the documents.

        Returns (documents, failed), where failed is a list of
        {"url": ..., "reason": ...} dicts for every URL that could not be
        loaded.
        """
        all_documents = []
        failed = []
        for url in urls:
            print(f"Loading: {url}")
            docs, reason = WebDocumentLoader.load_url(url)
            if reason:
                failed.append({"url": url, "reason": reason})
            all_documents.extend(docs)
        return all_documents, failed
