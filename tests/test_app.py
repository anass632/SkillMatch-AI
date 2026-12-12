"""Streamlit UI tests using streamlit.testing.v1.AppTest.

AppTest cannot drive a real file upload, so ``st.file_uploader`` is patched
to return an in-memory file object.
"""

import unittest
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

import json

from tests.helpers import PROJECT_ROOT, make_image_only_pdf, make_text_pdf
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
        self.assertEqual(len(app.sidebar.selectbox), 4)  # 3 filters + level
        self.assertEqual(len(app.sidebar.radio), 1)       # ranking method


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
            "👤 Candidate Profile", "🏆 Top 10 Matching Jobs", "🗺️ Learning Roadmap", "🛠️ CV Skills Extraction", "🎯 Skill Gap Analysis",
            "🌍 Global Skill Gap Analysis", "🎯 Recommended Skills to Learn",
            "🏆 Top 5 Skills to Improve", "💾 Export Recommendations",
            "📄 Download Analysis Report",
        ):
            self.assertIn(section, headers)

    def test_dashboard_kpis(self):
        metrics = {m.label: m.value for m in self.app.metric}
        self.assertEqual(metrics["Total Job Offers"], "210")
        self.assertEqual(metrics["Best Match"], "92.83%")      # hybrid Match Score
        self.assertEqual(metrics["Skill Coverage"], "88.89%")

    def test_detected_level(self):
        self.assertTrue(any("Detected level: **Internship**" in m.value for m in self.app.markdown))

    def test_top_10_table_hybrid(self):
        top = self.app.dataframe[0].value
        self.assertEqual(len(top), 10)
        self.assertEqual(int(top.iloc[0]["id"]), 135)
        for column in ("Matching Percentage", "Text Score", "Skill Coverage", "Level Fit"):
            self.assertIn(column, top.columns)
        self.assertTrue(top["Matching Percentage"].is_monotonic_decreasing)
        self.assertGreaterEqual((top["type"] == "Internship").sum(), 7)

    def test_text_only_mode_reproduces_tfidf_ranking(self):
        self.app.sidebar.radio[0].set_value("Text similarity only").run()
        try:
            top = self.app.dataframe[0].value
            self.assertEqual(top["id"].tolist(), [42, 191, 170, 59, 135, 190, 100, 174, 130, 111])
            metrics = {m.label: m.value for m in self.app.metric}
            self.assertEqual(metrics["Best Match"], "36.38%")
        finally:
            self.app.sidebar.radio[0].set_value("Hybrid match (recommended)").run()

    def test_manual_level_override(self):
        self.app.sidebar.selectbox[3].select("Senior").run()
        try:
            top = self.app.dataframe[0].value
            self.assertGreaterEqual((top["type"] == "Senior").sum(), 5)
            self.assertTrue(any("Level set manually: **Senior**" in m.value for m in self.app.markdown))
        finally:
            self.app.sidebar.selectbox[3].select("Auto-detect from CV").run()

    def test_profile_summary_shown(self):
        self.assertTrue(any(i.value.startswith("Internship profile with a bachelor's degree")
                            for i in self.app.info))

    def test_job_comparison(self):
        self.assertEqual(self.app.multiselect[0].value, [135, 176, 126])
        frames = [d.value for d in self.app.dataframe]
        self.assertTrue(any(list(f.columns) == ["#135 AI Engineer", "#176 AI Developer", "#126 AI Engineer"]
                            for f in frames))
        self.app.multiselect[0].set_value([135]).run()
        try:
            self.assertTrue(any("at least two jobs" in c.value for c in self.app.caption))
        finally:
            self.app.multiselect[0].set_value([135, 176, 126]).run()

    def test_learning_roadmap_table(self):
        roadmaps = [d.value for d in self.app.dataframe if "Stage" in d.value.columns]
        self.assertEqual(len(roadmaps), 1)
        stages = roadmaps[0]["Stage"].tolist()
        order = {"Foundation": 0, "Intermediate": 1, "Advanced": 2}
        self.assertEqual(stages, sorted(stages, key=order.get))
        labels = [b.label for b in self.app.get("download_button")]
        self.assertIn("📥 Download Learning Roadmap CSV", labels)

    def test_job_details_explanation(self):
        labels = [m.label for m in self.app.metric]
        for label in ("Text similarity", "Skill coverage", "Level fit"):
            self.assertIn(label, labels)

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


class AppWithEvaluationCvsTests(unittest.TestCase):
    """Run the whole app once per fictional evaluation CV (as a generated PDF)."""

    FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "cvs"

    def test_every_fixture_cv_runs_and_matches_expected_level(self):
        labels = json.loads((self.FIXTURES / "labels.json").read_text())
        for name, label in labels.items():
            if not name.endswith(".txt"):
                continue
            with self.subTest(cv=name):
                text = (self.FIXTURES / name).read_text(encoding="utf-8")
                app = run_app(FakeUpload(make_text_pdf([text]), name.replace(".txt", ".pdf")))
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)
                self.assertTrue(any(f"Detected level: **{label['level']}**" in m.value
                                    for m in app.markdown))
                top = app.dataframe[0].value
                self.assertEqual(len(top), 10)
                self.assertTrue(((top["Matching Percentage"] >= 0) & (top["Matching Percentage"] <= 100)).all())


if __name__ == "__main__":
    unittest.main()
