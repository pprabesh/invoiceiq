"""Read PDFs locally with PyMuPDF.

Claude reads the PDF itself in extract.py, so this module is for everything around that:
spotting scanned pages, pulling page text for search (step 6), and rendering page images
for the review screen (step 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

# A page with fewer real characters than this is treated as a scan (image only).
MIN_TEXT_CHARS = 20


@dataclass(frozen=True)
class PageInfo:
    number: int  # 1-based
    text: str
    is_scanned: bool


def read_pages(pdf_path: str | Path) -> list[PageInfo]:
    """Return the text layer of every page and whether the page looks scanned."""
    with pymupdf.open(pdf_path) as doc:
        pages = []
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            pages.append(PageInfo(number=i, text=text, is_scanned=len(text) < MIN_TEXT_CHARS))
    return pages


def is_scanned(pdf_path: str | Path) -> bool:
    """True when any page has no usable text layer."""
    return any(p.is_scanned for p in read_pages(pdf_path))


def render_page(pdf_path: str | Path, page_number: int, dpi: int = 110) -> bytes:
    """PNG bytes of one page (1-based), for showing next to the extracted fields."""
    with pymupdf.open(pdf_path) as doc:
        return doc[page_number - 1].get_pixmap(dpi=dpi).tobytes("png")
