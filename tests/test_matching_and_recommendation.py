"""TF-IDF matching, ranking, filters, skill gap and demand tests."""

import unittest

import numpy as np
import pandas as pd

import tests.helpers  # noqa: F401
from src.config import SAMPLE_CV_PATH
from src.cv_parser import extract_text_from_pdf
from src.data_loader import get_all_skills, load_jobs
from src.matching import ALL, build_tfidf, filter_jobs, rank_jobs
from src.preprocessing import preprocess_text
from src.recommendation import (
    compute_skill_gap,
    job_skill_gap,
    priority_from_demand,
    skill_demand,
)
from src.skill_extraction import extract_cv_skills


def toy_jobs() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 2, 3],
        "role": ["AI Engineer", "AI Developer", "AI Engineer"],
        "type": ["Internship", "Senior", "Junior"],
        "experience": ["0", "5-10", "0-1"],
        "qualification": ["Bachelors", "Masters", "Bachelors"],
        "tech_skills": ["Python, ML", "Docker, Kubernetes, Python", "SQL, Python, "],
        "job_desc_final": [
            "python machine learning model",
            "docker kubernetes deployment cloud",
            "sql database python",
        ],
    })


class MatchingTests(unittest.TestCase):

    def setUp(self):
        self.jobs = toy_jobs()
        self.vectorizer, self.matrix = build_tfidf(self.jobs["job_desc_final"])

    def test_tfidf_shape(self):
        self.assertEqual(self.matrix.shape[0], 3)

    def test_scores_in_unit_interval_and_sorted(self):
        ranked = rank_jobs("python machine learning", self.vectorizer, self.matrix, self.jobs)
        scores = ranked["Similarity Score"].to_numpy()
        self.assertTrue(((scores >= 0) & (scores <= 1 + 1e-9)).all())
        self.assertTrue(np.all(np.diff(scores) <= 1e-12))
        self.assertEqual(ranked.iloc[0]["id"], 1)

    def test_identical_text_scores_one(self):
        ranked = rank_jobs(self.jobs["job_desc_final"][1], self.vectorizer, self.matrix, self.jobs)
        self.assertEqual(ranked.iloc[0]["id"], 2)
        self.assertAlmostEqual(ranked.iloc[0]["Similarity Score"], 1.0, places=6)

    def test_empty_cv_gives_zero_scores(self):
        ranked = rank_jobs("", self.vectorizer, self.matrix, self.jobs)
        self.assertTrue((ranked["Similarity Score"] == 0).all())
        self.assertEqual(len(ranked), 3)

    def test_rank_does_not_modify_input(self):
        rank_jobs("python", self.vectorizer, self.matrix, self.jobs)
        self.assertNotIn("Similarity Score", self.jobs.columns)

    def test_filters(self):
        ranked = rank_jobs("python", self.vectorizer, self.matrix, self.jobs)
        filtered, fallback = filter_jobs(ranked, job_type="Senior")
        self.assertFalse(fallback)
        self.assertEqual(filtered["id"].tolist(), [2])

        filtered, fallback = filter_jobs(ranked, ALL, "0-1", "Bachelors")
        self.assertEqual(filtered["id"].tolist(), [3])

    def test_filters_keep_ranking_order(self):
        ranked = rank_jobs("python sql", self.vectorizer, self.matrix, self.jobs)
        filtered, _ = filter_jobs(ranked, qualification="Bachelors")
        self.assertEqual(filtered["id"].tolist(), [i for i in ranked["id"] if i in (1, 3)])

    def test_filters_fallback_when_empty(self):
        ranked = rank_jobs("python", self.vectorizer, self.matrix, self.jobs)
        filtered, fallback = filter_jobs(ranked, job_type="Senior", experience="0")
        self.assertTrue(fallback)
        self.assertEqual(len(filtered), 3)


class SkillGapTests(unittest.TestCase):

    def test_gap_and_coverage(self):
        gap = compute_skill_gap(["Python", "Docker", "SQL", "ML"], ["python", "ML", "Java"])
        self.assertEqual(gap.matched, ["Python", "ML"])
        self.assertEqual(gap.missing, ["Docker", "SQL"])
        self.assertAlmostEqual(gap.coverage, 50.0)

    def test_duplicates_in_required_are_counted_once(self):
        gap = compute_skill_gap(["Python", "Python", "SQL"], ["Python"])
        self.assertEqual(gap.required, ["Python", "SQL"])
        self.assertAlmostEqual(gap.coverage, 50.0)

    def test_no_required_skills(self):
        self.assertEqual(compute_skill_gap([], ["Python"]).coverage, 0.0)

    def test_no_cv_skills(self):
        gap = compute_skill_gap(["Python"], [])
        self.assertEqual(gap.missing, ["Python"])
        self.assertEqual(gap.coverage, 0.0)

    def test_job_skill_gap_ignores_trailing_commas(self):
        job = toy_jobs().iloc[2]
        gap = job_skill_gap(job, ["SQL"])
        self.assertEqual(gap.required, ["SQL", "Python"])


class DemandTests(unittest.TestCase):

    def test_priority_thresholds(self):
        self.assertEqual(priority_from_demand(30), "High")
        self.assertEqual(priority_from_demand(29.99), "Medium")
        self.assertEqual(priority_from_demand(15), "Medium")
        self.assertEqual(priority_from_demand(14.99), "Low")

    def test_demand_values_and_order(self):
        demand = skill_demand(toy_jobs(), ["Python", "Docker", "ML", "SQL", "Kubernetes"])
        self.assertEqual(demand.iloc[0]["Skill"], "Python")
        self.assertAlmostEqual(demand.iloc[0]["Demand (%)"], 100.0)
        # Ties (1/3 each) are broken alphabetically.
        self.assertEqual(demand["Skill"].tolist()[1:], ["Docker", "Kubernetes", "ML", "SQL"])
        self.assertTrue(demand["Demand (%)"].is_monotonic_decreasing)

    def test_skill_counted_once_per_job(self):
        jobs = toy_jobs().assign(tech_skills=["Python, Python", "Python", "SQL"])
        demand = skill_demand(jobs, ["Python"])
        self.assertAlmostEqual(demand.iloc[0]["Demand (%)"], 200 / 3)

    def test_empty_skill_list(self):
        demand = skill_demand(toy_jobs(), [])
        self.assertTrue(demand.empty)
        self.assertEqual(list(demand.columns), ["Skill", "Demand (%)", "Priority"])


class SampleCvEndToEndTests(unittest.TestCase):
    """Regression check on the real dataset with the fictional sample CV."""

    @classmethod
    def setUpClass(cls):
        cls.jobs = load_jobs()
        vectorizer, matrix = build_tfidf(cls.jobs["job_desc_final"])
        cv_text = extract_text_from_pdf(SAMPLE_CV_PATH.read_bytes())
        cls.ranked = rank_jobs(preprocess_text(cv_text)[2], vectorizer, matrix, cls.jobs)
        cls.cv_skills = extract_cv_skills(cv_text, get_all_skills(cls.jobs))

    # Reference values after the Phase 2 preprocessing fixes (protected
    # technical terms, contact details removed). Before them, notebook 02
    # gave job 42 at 0.345170 and top 10 [42, 191, 59, 190, 170, 135, 176,
    # 100, 130, 174].
    def test_best_job(self):
        self.assertEqual(self.ranked.iloc[0]["id"], 42)
        self.assertAlmostEqual(self.ranked.iloc[0]["Similarity Score"], 0.363802, places=5)

    def test_top_10(self):
        self.assertEqual(
            self.ranked["id"].head(10).tolist(),
            [42, 191, 170, 59, 135, 190, 100, 174, 130, 111],
        )

    def test_detected_skills(self):
        # "TensorFlow" is detected on its own (the CV does not mention PyTorch);
        # it still satisfies a job's "TensorFlow/PyTorch" requirement.
        for skill in ("Python", "SQL", "LangChain", "Hugging Face", "ML", "TensorFlow"):
            self.assertIn(skill, self.cv_skills)
        for skill in ("R", "C", "Docker", "Kubernetes", "PyTorch", "TensorFlow/PyTorch"):
            self.assertNotIn(skill, self.cv_skills)

    def test_best_job_coverage(self):
        gap = job_skill_gap(self.ranked.iloc[0], self.cv_skills)
        self.assertEqual(len(gap.required), 21)
        self.assertEqual(len(gap.matched), 10)
        self.assertAlmostEqual(gap.coverage, 47.619, places=2)


if __name__ == "__main__":
    unittest.main()
