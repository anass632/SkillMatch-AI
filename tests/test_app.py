"""Streamlit UI tests using streamlit.testing.v1.AppTest.

AppTest cannot drive a real file upload, so ``st.file_uploader`` is patched
to return an in-memory file object.
"""

import unittest
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.helpers import PROJECT_ROOT, make_image_only_pdf
from src.config import SAMPLE_CV_PATH

APP_PATH = str(PROJECT_ROOT / "app" / "main.py")
TIMEOUT = 120


class FakeUpload:
    def __init__(self, data: bytes, name: str = "cv.pdf"):
        self._data = data
        self.name = name
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


def run_app(upload: FakeUpload | None) -> AppTest:
    with mock.patch.object(st, "file_uploader", return_value=upload):
        app = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
        app.run()
    return app


class AppWithoutCvTests(unittest.TestCase):

    def test_starts_without_errors_and_shows_empty_state(self):
        app = run_app(None)
        self.assertEqual(len(app.exception), 0)
        headers = [h.value for h in app.header]
        self.assertIn("📄 Upload Your CV", headers)
        self.assertNotIn("🏆 Top 10 Matching Jobs", headers)
        self.assertEqual(len(app.sidebar.selectbox), 3)


class AppErrorStateTests(unittest.TestCase):

    def test_invalid_file_shows_error(self):
        app = run_app(FakeUpload(b"not a pdf", "cv.pdf"))
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("not a valid PDF" in e.value for e in app.error))
        self.assertNotIn("🏆 Top 10 Matching Jobs", [h.value for h in app.header])

    def test_scanned_pdf_shows_error(self):
        app = run_app(FakeUpload(make_image_only_pdf()))
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No text found" in e.value for e in app.error))


class AppWithSampleCvTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.upload = FakeUpload(SAMPLE_CV_PATH.read_bytes(), "sample_cv.pdf")
        cls.patcher = mock.patch.object(st, "file_uploader", return_value=cls.upload)
        cls.patcher.start()
        cls.app = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
        cls.app.run()

    @classmethod
    def tearDownClass(cls):
        cls.patcher.stop()

    def test_no_exceptions(self):
        self.assertEqual(len(self.app.exception), 0)

    def test_all_sections_rendered(self):
        headers = [h.value for h in self.app.header]
        for section in (
            "🏆 Top 10 Matching Jobs", "🛠️ CV Skills Extraction", "🎯 Skill Gap Analysis",
            "🌍 Global Skill Gap Analysis", "🎯 Recommended Skills to Learn",
            "🏆 Top 5 Skills to Improve", "💾 Export Recommendations",
            "📄 Download Analysis Report",
        ):
            self.assertIn(section, headers)

    def test_dashboard_kpis(self):
        metrics = {m.label: m.value for m in self.app.metric}
        self.assertEqual(metrics["Total Job Offers"], "210")
        self.assertEqual(metrics["Best Match"], "36.38%")
        self.assertEqual(metrics["Skill Coverage"], "47.62%")

    def test_top_10_table(self):
        top = self.app.dataframe[0].value
        self.assertEqual(len(top), 10)
        self.assertEqual(int(top.iloc[0]["id"]), 42)

    def test_top_5_numbering(self):
        bold = [m.value for m in self.app.markdown if m.value.startswith("**")]
        for rank in range(1, 6):
            self.assertTrue(any(v.startswith(f"**{rank}. ") for v in bold))

    def test_filter_and_fallback(self):
        self.app.sidebar.selectbox[0].select("Internship").run()
        top = self.app.dataframe[0].value
        self.assertTrue((top["type"] == "Internship").all())
        self.assertEqual(len(self.app.warning), 0)

        self.app.sidebar.selectbox[1].select("15+").run()  # Internship + 15+ years: no job
        self.assertTrue(any("No jobs match" in w.value for w in self.app.warning))
        self.assertEqual(len(self.app.dataframe[0].value), 10)

        self.app.sidebar.selectbox[0].select("All").run()
        self.app.sidebar.selectbox[1].select("All").run()
        self.assertEqual(len(self.app.exception), 0)

    def test_download_buttons(self):
        labels = [b.label for b in self.app.get("download_button")]
        self.assertIn("📥 Download Recommendations CSV", labels)
        self.assertIn("📥 Download PDF Report", labels)

    def test_app_writes_nothing_to_data_folder(self):
        processed = PROJECT_ROOT / "data" / "processed"
        before = {p.name: p.stat().st_mtime for p in processed.iterdir()}
        self.app.run()
        after = {p.name: p.stat().st_mtime for p in processed.iterdir()}
        self.assertEqual(before, after)

    def test_job_details_selection(self):
        self.app.selectbox[0].select(191).run()
        self.assertTrue(any(m.value == "### AI Developer" for m in self.app.markdown))


if __name__ == "__main__":
    unittest.main()
