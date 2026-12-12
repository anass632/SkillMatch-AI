"""Tests for the Phase 4 features: skill catalog, learning roadmap,
candidate profile, job comparison and the extended PDF report."""

import unittest

import pymupdf as fitz  # PyMuPDF ("fitz" is the deprecated import name)
import pandas as pd
import pyarrow as pa

import tests.helpers  # noqa: F401
from src.comparison import HAVE, MISSING, NOT_REQUIRED, compare_jobs
from src.config import COMPOSITE_SKILLS
from src.data_loader import get_all_skills, load_jobs
from src.profile import build_candidate_profile, detect_education
from src.recommendation import compute_skill_gap
from src.reporting import ROADMAP_ROWS_IN_REPORT, generate_pdf_report
from src.roadmap import ROADMAP_COLUMNS, build_learning_roadmap
from src.skill_catalog import CATEGORIES, SKILL_CATALOG, STAGES, skill_info


def toy_jobs() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 2, 3],
        "role": ["AI Engineer", "AI Developer", "AI Engineer"],
        "type": ["Junior", "Junior", "Senior"],
        "experience": ["0-1", "1-5", "5-10"],
        "qualification": ["Bachelors", "Bachelors", "Masters"],
        "tech_skills": ["Python, ML, Docker", "Python, Kubernetes, Docker", "Python, AWS/Azure, MLOps"],
        "Match Score": [0.9, 0.8, 0.7],
        "Text Score": [1.0, 0.9, 0.8],
        "Skill Coverage": [0.67, 0.33, 0.67],
        "Level Fit": [1.0, 1.0, 0.5],
        "Similarity Score": [0.4, 0.35, 0.3],
    })


class SkillCatalogTests(unittest.TestCase):

    def test_every_dataset_skill_is_catalogued(self):
        missing = get_all_skills(load_jobs()) - set(SKILL_CATALOG)
        self.assertEqual(missing, set())

    def test_composite_alternatives_are_catalogued(self):
        for alternatives in COMPOSITE_SKILLS.values():
            for skill in alternatives:
                self.assertIn(skill, SKILL_CATALOG)

    def test_entries_are_valid(self):
        for skill, info in SKILL_CATALOG.items():
            with self.subTest(skill=skill):
                self.assertIn(info.stage, STAGES)
                self.assertIn(info.category, CATEGORIES)
                self.assertTrue(info.description)
                if info.url is not None:
                    self.assertTrue(info.url.startswith("https://"))

    def test_unknown_skill(self):
        self.assertEqual(skill_info("Cobol").category, "Other")


class RoadmapTests(unittest.TestCase):

    def test_order_counts_and_columns(self):
        jobs = toy_jobs()
        roadmap = build_learning_roadmap(jobs, ["Python"], jobs)
        self.assertEqual(list(roadmap.columns), ROADMAP_COLUMNS)
        # ML (Foundation) first; Docker (Intermediate, 2 jobs) before AWS/Azure (1 job);
        # Kubernetes and MLOps (Advanced) last, alphabetical on ties.
        self.assertEqual(roadmap["Skill"].tolist(), ["ML", "Docker", "AWS/Azure", "Kubernetes", "MLOps"])
        self.assertEqual(roadmap.loc[1, "Needed by"], "2 / 3 matched jobs")
        self.assertAlmostEqual(roadmap.loc[1, "Market demand (%)"], 66.67)
        self.assertNotIn("Python", roadmap["Skill"].tolist())

    def test_composite_skill_not_in_roadmap_when_alternative_known(self):
        jobs = toy_jobs()
        roadmap = build_learning_roadmap(jobs, ["Python", "Azure"], jobs)
        self.assertNotIn("AWS/Azure", roadmap["Skill"].tolist())

    def test_empty_when_nothing_missing(self):
        jobs = toy_jobs()
        all_skills = ["Python", "ML", "Docker", "Kubernetes", "AWS", "MLOps"]
        roadmap = build_learning_roadmap(jobs, all_skills, jobs)
        self.assertTrue(roadmap.empty)
        self.assertEqual(list(roadmap.columns), ROADMAP_COLUMNS)


class ProfileTests(unittest.TestCase):

    DEMAND = {"Python": 100.0, "ML": 69.0, "AWS/Azure": 41.0, "Docker": 18.0, "SQL": 33.0}

    def test_education_detection(self):
        self.assertEqual(detect_education("MSc in Data Science, BSc in Maths"),
                         ["Master's degree", "Bachelor's degree"])
        self.assertEqual(detect_education("Diplôme d'ingénieur en informatique"), ["Engineering degree"])
        self.assertEqual(detect_education("PhD in Computer Vision"), ["PhD"])
        self.assertEqual(detect_education("Self-taught developer"), [])

    def test_profile_summary(self):
        text = "Senior Data Engineer\n6 years of experience\nMaster in CS\nPython, Docker, Azure"
        profile = build_candidate_profile(text, ["Python", "Docker", "Azure"], self.DEMAND)
        self.assertEqual(profile.level.level, "Senior")
        self.assertEqual(profile.education, ["Master's degree"])
        self.assertEqual(profile.focus_area, "Cloud & MLOps")
        # Composite "AWS/Azure" counts as a strength through "Azure"; Docker is below 20%.
        self.assertEqual([s for s, _ in profile.market_strengths], ["Python", "AWS/Azure"])
        self.assertIn("Senior profile with a master's degree", profile.summary)
        self.assertIn("in-demand skills: Python, AWS/Azure", profile.summary)

    def test_article_and_unknown_level(self):
        profile = build_candidate_profile("Engineering degree; Python", ["Python"], self.DEMAND)
        self.assertTrue(profile.summary.startswith(
            "Profile with undetermined seniority with an engineering degree"))

    def test_empty_cv(self):
        profile = build_candidate_profile("", [], self.DEMAND)
        self.assertIsNone(profile.focus_area)
        self.assertEqual(profile.skills_by_category, {})
        self.assertEqual(profile.market_strengths, [])


class ComparisonTests(unittest.TestCase):

    def test_summary_and_skill_matrix(self):
        summary, skills = compare_jobs(toy_jobs().head(2), ["Python", "Docker"])
        self.assertEqual(list(summary.columns), ["#1 AI Engineer", "#2 AI Developer"])
        self.assertEqual(summary.loc["Skill Coverage", "#1 AI Engineer"], "67% (2/3)")
        self.assertEqual(summary.loc["Missing skills", "#2 AI Developer"], "1")
        # Skills required by both jobs come first.
        self.assertEqual(skills.index.tolist()[:2], ["Docker", "Python"])
        self.assertEqual(skills.loc["ML", "#1 AI Engineer"], MISSING)
        self.assertEqual(skills.loc["ML", "#2 AI Developer"], NOT_REQUIRED)
        self.assertEqual(skills.loc["Python", "#2 AI Developer"], HAVE)

    def test_tables_are_arrow_serializable(self):
        summary, skills = compare_jobs(toy_jobs(), ["Python"])
        pa.Table.from_pandas(summary)
        pa.Table.from_pandas(skills)


class ExtendedReportTests(unittest.TestCase):

    def _report_text(self, roadmap_rows: int) -> str:
        jobs = toy_jobs()
        cv_skills = ["Python", "Docker"]
        profile = build_candidate_profile("Junior dev, 2 years of experience. BSc.", cv_skills,
                                          {"Python": 100.0})
        roadmap = pd.concat([build_learning_roadmap(jobs, cv_skills, jobs)] * roadmap_rows,
                            ignore_index=True)
        pdf = generate_pdf_report(
            total_jobs=3, cv_skills=cv_skills, best_job=jobs.iloc[0],
            skill_gap=compute_skill_gap(["Python", "ML"], cv_skills), top_jobs=jobs,
            top_recommendations=pd.DataFrame({"Skill": ["ML"], "Demand (%)": [50.0], "Priority": ["High"]}),
            score_column="Match Score", profile=profile, roadmap=roadmap,
        )
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            return "".join(page.get_text() for page in doc)

    def test_sections_and_breakdown(self):
        text = self._report_text(roadmap_rows=1)
        for expected in ("1. Candidate Profile", "Junior", "Bachelor's degree",
                         "Top 10 Matching Jobs", "Skills", "Level", "90.00%",
                         "Learning Roadmap", "Kubernetes"):
            self.assertIn(expected, text)

    def test_long_roadmap_is_truncated(self):
        text = self._report_text(roadmap_rows=4)   # 4 x 4 = 16 rows
        self.assertIn(f"and {16 - ROADMAP_ROWS_IN_REPORT} more skills", text)


if __name__ == "__main__":
    unittest.main()
