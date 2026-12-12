"""Text preprocessing, skill extraction and alias detection tests."""

import unittest

import tests.helpers  # noqa: F401
from src.preprocessing import preprocess_text, remove_contact_details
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

    def test_protected_technical_terms_are_not_lemmatized(self):
        _, clean, _ = preprocess_text("Pandas Keras CSS CS iOS AWS Kubernetes JS")
        self.assertEqual(clean, ["pandas", "keras", "css", "cs", "ios", "aws", "kubernetes", "js"])

    def test_regular_plurals_are_still_lemmatized(self):
        _, clean, _ = preprocess_text("tools libraries LLMs teams")
        self.assertEqual(clean, ["tool", "library", "llm", "team"])

    def test_stopwords_removed_after_punctuation(self):
        # "and," must be recognized as the stop word "and".
        _, clean, _ = preprocess_text("Python, and, SQL")
        self.assertEqual(clean, ["python", "sql"])

    def test_contact_details_removed(self):
        text = ("jane.doe@mail.com | +216 22 333 444 | (555) 123-4567 | "
                "linkedin.com/in/jane-doe | https://github.com/jane | www.jane.dev")
        _, clean, _ = preprocess_text(text)
        joined = " ".join(clean)
        for fragment in ("@", "216", "555", "linkedin.com", "github.com", "jane.dev"):
            self.assertNotIn(fragment, joined)

    def test_contact_removal_keeps_technical_terms_and_years(self):
        text = "ASP.NET, C#/.NET, Node.js/React, socket.io, Make.com, CI/CD, 2023 - 2026, 5+ years"
        self.assertEqual(remove_contact_details(text), text)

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
