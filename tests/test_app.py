"""Streamlit UI tests using streamlit.testing.v1.AppTest.

AppTest cannot drive a real file upload, so ``st.file_uploader`` is patched
to return an in-memory file object.
"""

import json
import unittest
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.helpers import PROJECT_ROOT, make_image_only_pdf, make_text_pdf
from src.config import SAMPLE_CV_PATH

APP_PATH = str(PROJECT_ROOT / "app" / "main.py")
TIMEOUT = 120
TABS = ["Matches", "Profile & skill gap", "Learning roadmap", "Market insights", "Report & export"]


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


def metrics(app: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in app.metric}


def subheaders(app: AppTest) -> list[str]:
    return [h.value for h in app.subheader]


class AppWithoutCvTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = run_app(None)

    def test_starts_without_errors(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(self.app.error), 0)

    def test_empty_state(self):
        self.assertIn("Upload your CV", subheaders(self.app))
        self.assertIn("Job market at a glance", subheaders(self.app))
        self.assertEqual(len(self.app.tabs), 0)
        values = metrics(self.app)
        self.assertEqual(values["Job offers"], "210")
        self.assertEqual(values["Distinct skills"], "61")
        self.assertEqual(len(self.app.get("plotly_chart")), 1)

    def test_sidebar_controls(self):
        self.assertEqual(len(self.app.sidebar.selectbox), 4)  # 3 filters + level
        self.assertEqual(len(self.app.sidebar.radio), 1)       # ranking method


class AppErrorStateTests(unittest.TestCase):

    def test_invalid_file_shows_error(self):
        app = run_app(FakeUpload(b"not a pdf", "cv.pdf"))
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("not a valid PDF" in e.value for e in app.error))
        self.assertEqual(len(app.tabs), 0)

    def test_scanned_pdf_shows_error(self):
        app = run_app(FakeUpload(make_image_only_pdf()))
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No text found" in e.value for e in app.error))
        self.assertEqual(len(app.tabs), 0)


class AppFileNameTests(unittest.TestCase):

    def test_file_name_is_not_rendered_as_markdown(self):
        name = "[click me](https://example.com) **bold** `x`.pdf"
        app = run_app(FakeUpload(SAMPLE_CV_PATH.read_bytes(), name))
        message = next(s.value for s in app.success if s.value.startswith("CV analysed"))
        self.assertIn("`[click me](https://example.com) **bold** 'x'.pdf`", message)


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
        self.assertEqual(len(self.app.error), 0)

    def test_tabs_and_sections(self):
        self.assertEqual([t.label for t in self.app.tabs], TABS)
        for section in (
            "Top 10 matching jobs", "Job details", "Compare jobs", "Candidate profile",
            "Skill gap: best matching job", "Skill gap: whole job market",
            "Learning roadmap", "Top 5 skills to improve",
            "Demand for your missing skills", "Download your analysis",
        ):
            self.assertIn(section, subheaders(self.app))

    def test_kpi_row(self):
        values = metrics(self.app)
        self.assertEqual(values["Best match"], "92.8%")      # hybrid Match Score
        self.assertEqual(values["Skill coverage"], "89%")
        self.assertEqual(values["Skills detected"], "19")
        self.assertEqual(values["Your level"], "Internship")
        self.assertEqual(values["Jobs analysed"], "210")

    def test_charts_rendered(self):
        # match breakdown (Matches tab) + demand chart (Market tab)
        self.assertEqual(len(self.app.get("plotly_chart")), 2)

    def test_detected_level_and_profile(self):
        self.assertTrue(any("Detected level: **Internship**" in m.value for m in self.app.markdown))
        self.assertTrue(any(i.value.startswith("Internship profile with a bachelor's degree")
                            for i in self.app.info))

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
            self.assertEqual(metrics(self.app)["Best match"], "36.4%")
            self.assertEqual(len(self.app.get("plotly_chart")), 2)  # similarity chart instead
        finally:
            self.app.sidebar.radio[0].set_value("Hybrid match (recommended)").run()

    def test_manual_level_override(self):
        self.app.sidebar.selectbox[3].select("Senior").run()
        try:
            top = self.app.dataframe[0].value
            self.assertGreaterEqual((top["type"] == "Senior").sum(), 5)
            self.assertTrue(any("Level set manually: **Senior**" in m.value for m in self.app.markdown))
            self.assertEqual(metrics(self.app)["Your level"], "Senior")
        finally:
            self.app.sidebar.selectbox[3].select("Auto-detect from CV").run()

    def test_filter_and_fallback(self):
        self.app.sidebar.selectbox[0].select("Internship").run()
        top = self.app.dataframe[0].value
        self.assertTrue((top["type"] == "Internship").all())
        self.assertEqual(len(self.app.warning), 0)
        self.assertEqual(metrics(self.app)["Jobs analysed"], "70")

        self.app.sidebar.selectbox[1].select("15+").run()  # Internship + 15+ years: no job
        self.assertTrue(any("No jobs match" in w.value for w in self.app.warning))
        self.assertEqual(len(self.app.dataframe[0].value), 10)

        self.app.sidebar.selectbox[0].select("All").run()
        self.app.sidebar.selectbox[1].select("All").run()
        self.assertEqual(len(self.app.exception), 0)

    def test_job_details_selection_and_explanation(self):
        self.app.selectbox[0].select(191).run()
        self.assertTrue(any(m.value == "### AI Developer" for m in self.app.markdown))
        values = metrics(self.app)
        for label in ("Match", "Text similarity", "Skill coverage (job)", "Level fit"):
            self.assertIn(label, values)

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

    def test_top_5_skills(self):
        labels = [m.label for m in self.app.metric]
        for rank in range(1, 6):
            self.assertTrue(any(label.startswith(f"{rank}. ") for label in labels))
        self.assertEqual(metrics(self.app)["1. AWS/Azure"], "41%")

    def test_download_buttons(self):
        labels = [b.label for b in self.app.get("download_button")]
        for label in ("Download PDF Report", "Download Recommendations CSV",
                      "Download learning roadmap (CSV)"):
            self.assertIn(label, labels)

    def test_technical_details(self):
        values = metrics(self.app)
        self.assertEqual(values["TF-IDF features"], "1000")
        self.assertTrue(any(t.label == "Extracted CV text" for t in self.app.text_area))

    def test_app_writes_nothing_to_data_folder(self):
        processed = PROJECT_ROOT / "data" / "processed"
        before = {p.name: p.stat().st_mtime for p in processed.iterdir()}
        self.app.run()
        after = {p.name: p.stat().st_mtime for p in processed.iterdir()}
        self.assertEqual(before, after)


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
                self.assertEqual(metrics(app)["Your level"], label["level"])
                self.assertEqual([t.label for t in app.tabs], TABS)
                top = app.dataframe[0].value
                self.assertEqual(len(top), 10)
                self.assertTrue(((top["Matching Percentage"] >= 0) & (top["Matching Percentage"] <= 100)).all())


if __name__ == "__main__":
    unittest.main()
