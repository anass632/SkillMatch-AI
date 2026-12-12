"""Seniority estimation, composite skills, hybrid ranking and evaluation tests."""

import contextlib
import io
import unittest

import pandas as pd

import tests.helpers  # noqa: F401
from src.config import MATCH_WEIGHTS
from src.evaluation import Evaluator, load_cases, main as evaluation_main, weight_grid
from src.matching import build_tfidf, hybrid_rank, rank_jobs
from src.profile import estimate_level, estimate_years_of_experience, level_fit
from src.recommendation import compute_skill_gap
from src.skill_extraction import extract_cv_skills, has_skill


class YearsAndLevelTests(unittest.TestCase):

    def test_years_patterns(self):
        self.assertEqual(estimate_years_of_experience("8 years of experience"), 8)
        self.assertEqual(estimate_years_of_experience("10+ years in software"), 10)
        self.assertEqual(estimate_years_of_experience("1.5 years; later 3 yrs"), 3)
        self.assertIsNone(estimate_years_of_experience("a 4-year degree, 6-month internship"))
        self.assertIsNone(estimate_years_of_experience("Graduated in 2024"))

    def test_levels(self):
        cases = {
            "Data Scientist\nOver 6 years building models": "Senior",
            "Principal Engineer\nPython": "Senior",
            "Backend developer\n3 years of experience with Django": "Junior",
            "Junior Data Analyst\nSQL, Excel": "Junior",
            "Master's student in AI looking for a PFE internship": "Internship",
            "Graduation expected June 2027": "Internship",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(estimate_level(text).level, expected)

    def test_years_win_over_student_keywords(self):
        # A professional who mentions a past internship is not an intern.
        text = "ML Engineer\n2 years of experience. Previously ML intern at DataLab."
        self.assertEqual(estimate_level(text).level, "Junior")

    def test_senior_keyword_only_trusted_in_headline(self):
        text = "Junior Developer\n" + "x " * 300 + "worked closely with senior engineers"
        self.assertEqual(estimate_level(text).level, "Junior")

    def test_unknown_level(self):
        estimate = estimate_level("Python, SQL, Docker")
        self.assertIsNone(estimate.level)
        self.assertIn("no experience", estimate.reason)

    def test_level_fit(self):
        self.assertEqual(level_fit("Junior", "Junior"), 1.0)
        self.assertEqual(level_fit("Junior", "Senior"), 0.5)
        self.assertEqual(level_fit("Internship", "Senior"), 0.0)
        self.assertEqual(level_fit(None, "Senior"), 0.5)
        self.assertEqual(level_fit(None, "Internship"), 0.5)


class CompositeSkillTests(unittest.TestCase):

    def test_alternatives_are_detected(self):
        found = extract_cv_skills("Deployed PyTorch models on Azure", ["Python"])
        self.assertIn("PyTorch", found)
        self.assertIn("Azure", found)
        self.assertNotIn("TensorFlow/PyTorch", found)  # no false claim of both

    def test_has_skill(self):
        cv = {"pytorch", "azure", "python"}
        self.assertTrue(has_skill("TensorFlow/PyTorch", cv))
        self.assertTrue(has_skill("AWS/Azure", cv))
        self.assertTrue(has_skill("Python", cv))
        self.assertFalse(has_skill("CI/CD", {"ci", "cd"}))   # not a composite
        self.assertFalse(has_skill("Docker", cv))

    def test_skill_gap_uses_composites(self):
        gap = compute_skill_gap(["AWS/Azure", "TensorFlow/PyTorch", "Docker"], ["Azure", "TensorFlow"])
        self.assertEqual(gap.matched, ["AWS/Azure", "TensorFlow/PyTorch"])
        self.assertEqual(gap.missing, ["Docker"])


class HybridRankTests(unittest.TestCase):

    def setUp(self):
        self.jobs = pd.DataFrame({
            "id": [1, 2, 3],
            "type": ["Senior", "Internship", "Junior"],
            "tech_skills": ["Python, Kubernetes", "Python, SQL", "Docker"],
            "job_desc_final": ["python kubernetes senior", "python sql intern", "docker"],
        })
        vectorizer, matrix = build_tfidf(self.jobs["job_desc_final"])
        self.ranked = rank_jobs("python kubernetes", vectorizer, matrix, self.jobs)

    def test_columns_and_bounds(self):
        out = hybrid_rank(self.ranked, ["Python", "SQL"], "Internship")
        for column in ("Text Score", "Skill Coverage", "Level Fit", "Match Score"):
            self.assertTrue(((out[column] >= 0) & (out[column] <= 1 + 1e-9)).all(), column)
        self.assertAlmostEqual(out["Text Score"].max(), 1.0)
        self.assertTrue(out["Match Score"].is_monotonic_decreasing)

    def test_match_score_is_weighted_sum(self):
        out = hybrid_rank(self.ranked, ["Python"], "Junior")
        expected = (MATCH_WEIGHTS["text"] * out["Text Score"]
                    + MATCH_WEIGHTS["skills"] * out["Skill Coverage"]
                    + MATCH_WEIGHTS["level"] * out["Level Fit"])
        pd.testing.assert_series_equal(out["Match Score"], expected, check_names=False)

    def test_level_changes_ranking(self):
        # Neutral CV text ("python" appears in jobs 1 and 2 equally).
        vectorizer, matrix = build_tfidf(self.jobs["job_desc_final"])
        ranked = rank_jobs("python", vectorizer, matrix, self.jobs)
        self.assertEqual(hybrid_rank(ranked, ["Python"], "Internship").iloc[0]["id"], 2)
        self.assertEqual(hybrid_rank(ranked, ["Python"], "Senior").iloc[0]["id"], 1)

    def test_text_only_weights_reproduce_tfidf_order(self):
        out = hybrid_rank(self.ranked, ["Docker"], "Junior", {"text": 1.0, "skills": 0.0, "level": 0.0})
        self.assertEqual(out["id"].tolist(), self.ranked["id"].tolist())

    def test_empty_cv(self):
        vectorizer, matrix = build_tfidf(self.jobs["job_desc_final"])
        ranked = rank_jobs("", vectorizer, matrix, self.jobs)
        out = hybrid_rank(ranked, [], None)
        self.assertTrue((out["Text Score"] == 0).all())
        self.assertTrue((out["Skill Coverage"] == 0).all())

    def test_weight_grid(self):
        grid = weight_grid(0.1)
        self.assertTrue(all(abs(sum(w.values()) - 1) < 1e-9 for w in grid))
        self.assertTrue(all(w["text"] > 0 for w in grid))


class EvaluationRegressionTests(unittest.TestCase):
    """Guards the Phase 3 result: hybrid beats TF-IDF on level fit and coverage."""

    @classmethod
    def setUpClass(cls):
        evaluator = Evaluator(load_cases())
        cls.baseline = evaluator.evaluate(None).mean()
        cls.hybrid = evaluator.evaluate(MATCH_WEIGHTS).mean()

    def test_hybrid_improves_level_and_coverage(self):
        self.assertGreater(self.hybrid["Level@10"], self.baseline["Level@10"] + 0.2)
        self.assertGreater(self.hybrid["Coverage@1"], self.baseline["Coverage@1"])

    def test_evaluation_script_runs(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            evaluation_main()
        self.assertIn("(configured)", output.getvalue())

    def test_hybrid_keeps_profile_relevance(self):
        self.assertGreaterEqual(self.hybrid["Focus@10"], self.baseline["Focus@10"] - 1e-9)


if __name__ == "__main__":
    unittest.main()
