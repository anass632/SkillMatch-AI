"""CV upload / PDF extraction tests."""

import unittest

from tests.helpers import (
    make_blank_pdf,
    make_encrypted_pdf,
    make_image_only_pdf,
    make_text_pdf,
    make_two_column_pdf,
)
from src.config import SAMPLE_CV_PATH
from src.cv_parser import CVParsingError, extract_text_from_pdf


class ValidPdfTests(unittest.TestCase):

    def test_sample_cv_text_is_extracted(self):
        text = extract_text_from_pdf(SAMPLE_CV_PATH.read_bytes())
        self.assertIn("ALEX MORGAN", text)
        self.assertIn("Python", text)

    def test_multi_page_pdf_keeps_all_pages(self):
        text = extract_text_from_pdf(make_text_pdf(["Page one Python", "Page two Docker", "Page three SQL"]))
        for word in ("Python", "Docker", "SQL"):
            self.assertIn(word, text)

    def test_unusual_layout_is_extracted(self):
        text = extract_text_from_pdf(make_two_column_pdf())
        self.assertIn("SKILLS", text)
        self.assertIn("TensorFlow", text)


class InvalidPdfTests(unittest.TestCase):

    def assertRejected(self, data: bytes, message_part: str, **kwargs):
        with self.assertRaises(CVParsingError) as ctx:
            extract_text_from_pdf(data, **kwargs)
        self.assertIn(message_part.lower(), str(ctx.exception).lower())

    def test_empty_file(self):
        self.assertRejected(b"", "empty")

    def test_not_a_pdf(self):
        self.assertRejected(b"Hello, I am a text file renamed to cv.pdf", "not a valid pdf")

    def test_docx_like_binary(self):
        self.assertRejected(b"PK\x03\x04" + b"\x00" * 200, "not a valid pdf")

    def test_corrupted_pdf(self):
        self.assertRejected(b"%PDF-1.7\n" + b"\x00garbage\xff" * 50, "corrupted")

    def test_truncated_pdf(self):
        data = make_text_pdf(["Python developer"])
        self.assertRejected(data[: len(data) // 3], "")  # any CVParsingError

    def test_blank_pdf(self):
        self.assertRejected(make_blank_pdf(), "no text found")

    def test_image_only_pdf(self):
        self.assertRejected(make_image_only_pdf(), "scanned")

    def test_encrypted_pdf(self):
        self.assertRejected(make_encrypted_pdf(), "password")

    def test_too_large_file(self):
        oversized = b"%PDF-1.7\n" + b"0" * (6 * 1024 * 1024)
        self.assertRejected(oversized, "too large")

    def test_too_many_pages(self):
        self.assertRejected(make_text_pdf(["text"] * 3), "pages", max_pages=2)

    def test_too_much_text(self):
        self.assertRejected(make_text_pdf(["Python developer " * 40]), "too much text", max_chars=100)

    def test_rejections_are_logged_without_content(self):
        secret = "Jane Secret-Name"
        with self.assertLogs("src.cv_parser", level="INFO") as logs:
            with self.assertRaises(CVParsingError):
                # Rejected *after* text extraction, so the content was read.
                extract_text_from_pdf(make_text_pdf([f"{secret} - Python developer"]), max_chars=10)
        joined = "\n".join(logs.output)
        self.assertIn("CV rejected: The PDF contains too much text", joined)
        self.assertNotIn(secret, joined)
        self.assertNotIn("Python", joined)


if __name__ == "__main__":
    unittest.main()
