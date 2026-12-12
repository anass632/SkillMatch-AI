"""Integrity tests for the processed job dataset."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import tests.helpers  # noqa: F401  (adds project root to sys.path)
from src.config import JOBS_DATA_PATH, REQUIRED_JOB_COLUMNS
from src.data_loader import DatasetError, get_all_skills, load_jobs
from src.skill_extraction import split_skills

EXPECTED_TYPES = {"Internship", "Junior", "Senior"}
EXPECTED_ROLES = {"AI Engineer", "AI Developer"}
EXPECTED_QUALIFICATIONS = {"Bachelors", "Bachelors/Masters", "Masters", "Not specified"}
EXPECTED_EXPERIENCE = {"0", "0-1", "1-5", "5-10", "10-15", "15+"}
# Known duplicated descriptions, kept on purpose (see project decisions).
KNOWN_DUPLICATE_DESCRIPTIONS = [[83, 127], [121, 131]]


class ProcessedDatasetTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_jobs()

    def test_has_required_columns_only(self):
        self.assertEqual(list(self.df.columns), REQUIRED_JOB_COLUMNS)

    def test_row_count(self):
        self.assertEqual(len(self.df), 210)

    def test_no_missing_values(self):
        self.assertEqual(int(self.df.isnull().sum().sum()), 0)

    def test_ids_are_unique_integers(self):
        self.assertTrue(pd.api.types.is_integer_dtype(self.df["id"]))
        self.assertFalse(self.df["id"].duplicated().any())

    def test_categories_are_expected(self):
        self.assertLessEqual(set(self.df["type"]), EXPECTED_TYPES)
        self.assertLessEqual(set(self.df["role"]), EXPECTED_ROLES)
        self.assertLessEqual(set(self.df["qualification"]), EXPECTED_QUALIFICATIONS)
        self.assertLessEqual(set(self.df["experience"].astype(str)), EXPECTED_EXPERIENCE)

    def test_job_descriptions_are_meaningful(self):
        self.assertTrue((self.df["job_desc"].str.strip().str.len() >= 50).all())
        self.assertTrue((self.df["job_desc_final"].str.strip().str.len() > 0).all())

    def test_every_job_has_technical_skills(self):
        self.assertTrue(self.df["tech_skills"].apply(lambda s: len(split_skills(s)) > 0).all())

    def test_no_empty_skill_names_after_split(self):
        for value in self.df["tech_skills"]:
            self.assertNotIn("", split_skills(value))

    def test_only_known_duplicate_descriptions(self):
        dupes = self.df[self.df["job_desc"].duplicated(keep=False)]
        groups = sorted(sorted(ids) for ids in dupes.groupby("job_desc")["id"].apply(list))
        self.assertEqual(groups, KNOWN_DUPLICATE_DESCRIPTIONS)

    def test_skill_name_variants_are_normalized(self):
        skills = get_all_skills(self.df)
        for variant in ("Ml", "Agent", "OpenAI API", "Anthropic /OpenAI SDKs",
                        "Github", "Numpy", "HuggingFace", "APIs"):
            self.assertNotIn(variant, skills)

    def test_job_text_has_no_lemmatizer_artifacts(self):
        tokens = set(" ".join(self.df["job_desc_final"]).split())
        self.assertIn("pandas", tokens)
        self.assertNotIn("panda", tokens)
        self.assertNotIn("kera", tokens)

    def test_processed_file_is_reproducible_from_raw(self):
        from src.prepare_data import RAW_JOBS_PATH, clean_jobs
        rebuilt = clean_jobs(pd.read_csv(RAW_JOBS_PATH))
        stored = pd.read_csv(JOBS_DATA_PATH)
        pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), stored, check_dtype=False)

    def test_all_skills_set(self):
        skills = get_all_skills(self.df)
        self.assertIn("Python", skills)
        self.assertNotIn("", skills)


class LoaderErrorTests(unittest.TestCase):

    def test_missing_file(self):
        with self.assertRaises(DatasetError):
            load_jobs(Path("/nonexistent/jobs.csv"))

    def test_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.csv"
            pd.DataFrame({"id": [1], "role": ["x"]}).to_csv(path, index=False)
            with self.assertRaises(DatasetError) as ctx:
                load_jobs(path)
            self.assertIn("missing columns", str(ctx.exception))

    def test_empty_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "jobs.csv"
            pd.DataFrame(columns=REQUIRED_JOB_COLUMNS).to_csv(path, index=False)
            with self.assertRaises(DatasetError):
                load_jobs(path)


if __name__ == "__main__":
    unittest.main()
