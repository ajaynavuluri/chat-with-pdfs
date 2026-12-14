"""PDF loading and chunking. Every chunk keeps its source file and page number."""
from dataclasses import dataclass, asdict

from pypdf import PdfReader


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int

    def to_dict(self):
        return asdict(self)


def load_pdf(file) -> list[tuple[int, str]]:
    """Return [(page_number, text)] for every page that has extractable text."""
    reader = PdfReader(file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((number, text))
    return pages


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring to cut at spaces."""
    if overlap >= chunk_size // 2:
        raise ValueError("overlap must be smaller than half of chunk_size")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + chunk_size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        if start > 0 and text[start - 1] != " ":  # begin on a word boundary
            nxt = text.find(" ", start)
            if nxt != -1:
                start = nxt + 1
    return chunks


def chunk_pages(pages, source: str, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks = []
    for page_number, text in pages:
        for n, piece in enumerate(split_text(text, chunk_size, overlap)):
            chunks.append(Chunk(f"{source}:{page_number}:{n}", piece, source, page_number))
    return chunks
