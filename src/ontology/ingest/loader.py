"""Document loading: Markdown directly, HTML via stdlib text extraction
(headings preserved as Markdown), PDF/DOCX via Docling (optional extra)."""

import re
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path

from ontology.exceptions import IngestError

MARKDOWN_SUFFIXES = {".md", ".markdown"}
HTML_SUFFIXES = {".html", ".htm"}
DOCLING_SUFFIXES = {".pdf", ".docx"}
SUPPORTED_SUFFIXES = MARKDOWN_SUFFIXES | HTML_SUFFIXES | DOCLING_SUFFIXES


def load_document(path: Path) -> str:
    """Return the document's text (Markdown where the format allows it)."""
    suffix = path.suffix.lower()
    if suffix in MARKDOWN_SUFFIXES:
        return path.read_text(encoding="utf-8")
    if suffix in HTML_SUFFIXES:
        return _html_to_markdownish(path.read_text(encoding="utf-8"))
    if suffix in DOCLING_SUFFIXES:
        return _convert_with_docling(path)
    raise IngestError(f"unsupported document type: {path}")


def iter_documents(path: Path) -> Iterator[Path]:
    """Yield supported documents: the file itself, or a sorted directory walk."""
    if path.is_file():
        yield path
        return
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
            yield candidate


def source_uri_for(path: Path) -> str:
    """Stable source identity: relative to the working directory when possible."""
    try:
        return path.resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


class _TextExtractor(HTMLParser):
    """Minimal HTML → Markdown-ish text: headings become '#' lines, block
    tags become newlines, script/style content is dropped."""

    _SKIP_TAGS = {"script", "style"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "section", "article"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS:
            self.parts.append("\n")
        elif len(tag) == 2 and tag.startswith("h") and tag[1] in "123456":
            self.parts.append("\n" + "#" * int(tag[1]) + " ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def _html_to_markdownish(html: str) -> str:
    extractor = _TextExtractor()
    extractor.feed(html)
    return re.sub(r"\n{3,}", "\n\n", "".join(extractor.parts)).strip()


def _convert_with_docling(path: Path) -> str:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise IngestError(
            "PDF/DOCX support needs the docling extra: uv sync --extra docling"
        ) from exc
    return DocumentConverter().convert(str(path)).document.export_to_markdown()
