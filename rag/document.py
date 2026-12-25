"""Extract text from PDFs and split it into page-attributed chunks."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import BinaryIO, Union

from pypdf import PdfReader

PDFSource = Union[bytes, BinaryIO, str]


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single 1-based PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A passage of text with the document and page it came from."""

    text: str
    source: str
    page: int


def extract_pages(pdf_source: PDFSource) -> list[PageText]:
    """Return the text of every non-empty page in a PDF.

    ``pdf_source`` may be raw PDF bytes, an open binary file object, or a path.
    """
    if pdf_source is None:
        raise ValueError("No PDF data provided.")

    if isinstance(pdf_source, bytes):
        stream: PDFSource = BytesIO(pdf_source)
    elif isinstance(pdf_source, str):
        stream = open(pdf_source, "rb")
    else:
        stream = pdf_source

    close_stream = isinstance(pdf_source, str)
    try:
        reader = PdfReader(stream)
        pages: list[PageText] = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(PageText(page_number=number, text=text))
        return pages
    finally:
        if close_stream:
            stream.close()


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping windows, snapping boundaries to word edges."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(normalized):
            break

        next_start = max(start + 1, end - overlap)
        if next_start < len(normalized) and normalized[next_start - 1] != " ":
            space = normalized.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageText],
    source: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Chunk each page separately so every chunk keeps an exact page citation."""
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(Chunk(text=piece, source=source, page=page.page_number))
    return chunks
