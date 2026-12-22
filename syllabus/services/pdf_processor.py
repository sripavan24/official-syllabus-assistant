from dataclasses import dataclass
from pathlib import Path

import pymupdf


class PDFProcessingError(ValueError):
    """Raised when a PDF cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


def extract_pdf_pages(file_path: str | Path) -> list[ExtractedPage]:
    try:
        with pymupdf.open(file_path) as pdf:
            pages = [
                ExtractedPage(page_number=index, text=page.get_text("text").strip())
                for index, page in enumerate(pdf, start=1)
            ]
    except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
        raise PDFProcessingError("The uploaded file is not a readable PDF.") from exc

    if not any(page.text for page in pages):
        raise PDFProcessingError(
            "No selectable text was found. Scanned PDFs require OCR and cannot be indexed."
        )
    return pages
