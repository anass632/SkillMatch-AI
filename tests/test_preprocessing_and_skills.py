"""Text preprocessing, skill extraction and alias detection tests."""

import unittest

import tests.helpers  # noqa: F401
from src.preprocessing import preprocess_text
from src.skill_extraction import extract_cv_skills, skill_in_text, split_skills


class PreprocessingTests(unittest.TestCase):

    def test_lowercase_stopwords_punctuation_lemmas(self):
        raw, clean, text = preprocess_text("The Models, and the APIs!")
        self.assertEqual(raw, ["the", "models,", "and", "the", "apis!"])
        self.assertEqual(clean, ["model", "apis"])
        self.assertEqual(text, "model apis")

    def test_keeps_plus_and_hash(self):
        _, clean, _ = preprocess_text("C++ and C# developer")
        self.assertIn("c++", clean)
        self.assertIn("c#", clean)

    def test_empty_input(self):
        self.assertEqual(preprocess_text(""), ([], [], ""))
        self.assertEqual(preprocess_text("   \n\t "), ([], [], ""))


class SkillExtractionTests(unittest.TestCase):

    KNOWN = ["Python", "R", "C", "C++", "C#", "ML", "SQL", "Docker", "Hugging Face", "CI/CD", ".NET"]

    def test_split_skills_drops_empty_entries(self):
        self.assertEqual(split_skills("Python, ML, , Docker, "), ["Python", "ML", "Docker"])
        self.assertEqual(split_skills(""), [])

    def test_single_letter_skills_are_whole_words(self):
        # 'R' and 'C' must not be found inside other words.
        self.assertEqual(extract_cv_skills("Programming in Python and Rust", ["R", "C"]), [])
        self.assertEqual(extract_cv_skills("Languages: R, C", ["R", "C"]), ["C", "R"])

    def test_c_does_not_match_cpp_or_csharp(self):
        self.assertEqual(extract_cv_skills("I write C++ and C#", ["C", "C++", "C#"]), ["C#", "C++"])

    def test_special_character_skills(self):
        found = extract_cv_skills("Set up CI/CD pipelines with .NET", self.KNOWN)
        self.assertIn("CI/CD", found)
        self.assertIn(".NET", found)

    def test_multi_word_skill_across_line_break(self):
        self.assertIn("Hugging Face", extract_cv_skills("Used Hugging\nFace models", self.KNOWN))

    def test_case_insensitive(self):
        self.assertEqual(extract_cv_skills("PYTHON and docker", ["Python", "Docker"]), ["Docker", "Python"])

    def test_aliases(self):
        found = extract_cv_skills("Machine learning with TensorFlow and HuggingFace", [])
        self.assertEqual(found, ["Hugging Face", "ML", "TensorFlow/PyTorch"])

    def test_no_skills_and_empty_text(self):
        self.assertEqual(extract_cv_skills("I like cooking", self.KNOWN), [])
        self.assertEqual(extract_cv_skills("", self.KNOWN), [])

    def test_skill_in_text_requires_lowercase_text(self):
        self.assertTrue(skill_in_text("SQL", "sql databases"))


if __name__ == "__main__":
    unittest.main()
