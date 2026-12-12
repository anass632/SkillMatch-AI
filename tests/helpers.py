"""Shared helpers for the test suite: synthetic PDF builders.

All PDFs created here are generated on the fly and contain fictional text.
"""

import sys
from pathlib import Path

import pymupdf as fitz  # PyMuPDF ("fitz" is the deprecated import name)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_text_pdf(pages: list[str]) -> bytes:
    """Build a PDF with one page per string."""
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(fitz.Rect(40, 40, 560, 800), text, fontsize=10)
    data = document.tobytes()
    document.close()
    return data


def make_blank_pdf(page_count: int = 1) -> bytes:
    """PDF whose pages contain nothing."""
    document = fitz.open()
    for _ in range(page_count):
        document.new_page()
    data = document.tobytes()
    document.close()
    return data


def make_image_only_pdf() -> bytes:
    """PDF containing an image but no extractable text (like a scanned CV)."""
    document = fitz.open()
    page = document.new_page()
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60), False)
    pixmap.clear_with(200)
    page.insert_image(fitz.Rect(50, 50, 300, 300), pixmap=pixmap)
    data = document.tobytes()
    document.close()
    return data


def make_encrypted_pdf(text: str = "Python developer") -> bytes:
    document = fitz.open()
    document.new_page().insert_text((50, 72), text)
    data = document.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner"
    )
    document.close()
    return data


def make_two_column_pdf() -> bytes:
    """Unusual layout: two text columns, bullets and irregular spacing."""
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(
        fitz.Rect(40, 40, 290, 800),
        "SKILLS\n•   Python ,   SQL\n•  Machine Learning\n•\tDocker",
        fontsize=10,
    )
    page.insert_textbox(
        fitz.Rect(310, 40, 560, 800),
        "EXPERIENCE\n– Built REST APIs\n– Used  TensorFlow  daily",
        fontsize=10,
    )
    data = document.tobytes()
    document.close()
    return data
