"""PDF report and CSV export tests."""

import io
import unittest

import pymupdf as fitz  # PyMuPDF ("fitz" is the deprecated import name)
import pandas as pd

import tests.helpers  # noqa: F401
from src.recommendation import compute_skill_gap, skill_demand
from src.reporting import generate_pdf_report


def build_report(role: str = "AI Engineer", skills=("Python", "Docker")) -> bytes:
    top_jobs = pd.DataFrame({
        "id": [1, 2],
        "role": [role, "AI Developer"],
        "type": ["Junior", "Senior"],
        "experience": ["0-1", "5-10"],
        "qualification": ["Bachelors", "Masters"],
        "Similarity Score": [0.42, 0.3],
    })
    recommendations = pd.DataFrame({
        "Skill": ["Docker", "C++ & C#"],
        "Demand (%)": [50.0, 10.0],
        "Priority": ["High", "Low"],
    })
    return generate_pdf_report(
        total_jobs=210,
        cv_skills=list(skills),
        best_job=top_jobs.iloc[0],
        skill_gap=compute_skill_gap(["Python", "Docker"], skills[:1]),
        top_jobs=top_jobs,
        top_recommendations=recommendations,
    )


class PdfReportTests(unittest.TestCase):

    def test_is_valid_pdf_with_expected_content(self):
        data = build_report()
        self.assertTrue(data.startswith(b"%PDF-"))
        with fitz.open(stream=data, filetype="pdf") as doc:
            text = "".join(page.get_text() for page in doc)
        for expected in ("SkillMatch AI", "Best Match", "42.00%", "50.00%", "Docker", "C++ & C#"):
            self.assertIn(expected, text)

    def test_special_characters_are_escaped(self):
        data = build_report(role="R&D <Engineer>")
        with fitz.open(stream=data, filetype="pdf") as doc:
            text = "".join(page.get_text() for page in doc)
        self.assertIn("R&D <Engineer>", text)

    def test_empty_skill_lists(self):
        data = build_report(skills=())
        self.assertTrue(data.startswith(b"%PDF-"))


class CsvExportTests(unittest.TestCase):

    def test_recommendations_csv_roundtrip(self):
        jobs = pd.DataFrame({"tech_skills": ["Python, SQL", "Python"]})
        demand = skill_demand(jobs, ["Python", "SQL"])
        loaded = pd.read_csv(io.StringIO(demand.to_csv(index=False)))
        self.assertEqual(list(loaded.columns), ["Skill", "Demand (%)", "Priority"])
        self.assertEqual(loaded["Skill"].tolist(), ["Python", "SQL"])


if __name__ == "__main__":
    unittest.main()
