"""Safe text extraction from uploaded CV PDFs (in memory, nothing written to disk)."""

import logging

import pymupdf as fitz  # PyMuPDF ("fitz" is the deprecated import name)

from src.config import MAX_CV_CHARS, MAX_CV_PAGES, MAX_CV_SIZE_MB

# Only the rejection reason and file size are logged - never CV content or file names.
logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


class CVParsingError(Exception):
    """Raised with a user-friendly message when a CV cannot be processed."""

    def __init__(self, message: str):
        super().__init__(message)
        logger.info("CV rejected: %s", message.split(".")[0])


def extract_text_from_pdf(
    pdf_bytes: bytes,
    max_size_mb: float = MAX_CV_SIZE_MB,
    max_pages: int = MAX_CV_PAGES,
    max_chars: int = MAX_CV_CHARS,
) -> str:
    """Validate a PDF and return its text.

    Raises:
        CVParsingError: empty / oversized / non-PDF / corrupted / encrypted /
            too many pages / too much text / no extractable text (e.g. scanned image).
    """
    if not pdf_bytes:
        raise CVParsingError("The uploaded file is empty.")

    size_mb = len(pdf_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        raise CVParsingError(
            f"The file is too large ({size_mb:.1f} MB). Maximum size is {max_size_mb} MB."
        )

    # PDF files start with "%PDF-" (a few producers add leading bytes; the
    # spec allows the header within the first 1024 bytes).
    if PDF_MAGIC not in pdf_bytes[:1024]:
        raise CVParsingError("This file is not a valid PDF document.")

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as error:
        raise CVParsingError(
            "The PDF could not be opened. It may be corrupted."
        ) from error

    with document:
        if document.needs_pass:
            raise CVParsingError("The PDF is password-protected. Please upload an unlocked file.")
        if document.page_count == 0:
            raise CVParsingError("The PDF has no pages.")
        if document.page_count > max_pages:
            raise CVParsingError(
                f"The PDF has {document.page_count} pages. "
                f"A CV should have at most {max_pages} pages."
            )
        try:
            text = "".join(page.get_text("text") for page in document)
        except Exception as error:
            raise CVParsingError(
                "The text of this PDF could not be read. It may be corrupted."
            ) from error

    if len(text) > max_chars:
        raise CVParsingError(
            f"The PDF contains too much text ({len(text):,} characters). "
            f"A CV should contain at most {max_chars:,} characters."
        )
    if not text.strip():
        raise CVParsingError(
            "No text found in this PDF. It may be a scanned document or an image; "
            "please upload a text-based PDF."
        )
    return text
