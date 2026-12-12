"""Build data/processed/job_descriptions_clean.csv from the raw dataset.

Reproduces the cleaning steps explored in notebooks/01_data_exploration.ipynb
as a single, repeatable script, plus a few additional fixes found during the
project audit (empty skills, remaining name variants, soft-skill variants).

Usage:
    python -m src.prepare_data
"""

from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, JOBS_DATA_PATH
from src.preprocessing import preprocess_text

RAW_JOBS_PATH: Path = DATA_DIR / "raw" / "Job_descriptions.csv"

OUTPUT_COLUMNS: list[str] = [
    "id", "role", "type", "job_desc", "year", "qualification",
    "experience", "tech_skills", "soft_skills", "job_desc_final",
]

# Raw-text fixes for missing separators (notebook 01).
TECH_SKILLS_TEXT_FIXES: dict[str, str] = {
    "NumPyHugging Face": "NumPy, Hugging Face",
    "Python. ML": "Python, ML",
    "SQL. LLMs": "SQL, LLMs",
    "Github TensorFlow/PyTorch": "GitHub, TensorFlow/PyTorch",
}

# Skill name variants -> canonical name.
SKILL_MAPPING: dict[str, str] = {
    # notebook 01
    "Huging Face": "Hugging Face",
    "HuggingFace": "Hugging Face",
    "LangCgain": "LangChain",
    "Prompt Enginerring": "Prompt Engineering",
    "Sytem Design": "System Design",
    "TemsorFlow/PyTorch": "TensorFlow/PyTorch",
    "TesnorFlow/PyTorch": "TensorFlow/PyTorch",
    "TesnorFlow/Pytorch": "TensorFlow/PyTorch",
    "TensorFlow/Pytorch": "TensorFlow/PyTorch",
    "Tensorflow/Pytorch": "TensorFlow/PyTorch",
    "Scikit-Learn": "Scikit-learn",
    "VectorDb": "VectorDB",
    "Github": "GitHub",
    "Numpy": "NumPy",
    "LLMS": "LLMs",
    "MLOPS": "MLOps",
    "AWS/ Azure": "AWS/Azure",
    "APIs": "API",
    "AIPs": "API",
    "APUIs": "API",
    "or AutoGen": "AutoGen",
    # added after the audit
    "Ml": "ML",
    "Agent": "Agents",
    "OpenAI API": "OpenAI",
    "Anthropic /OpenAI SDKs": "Anthropic/OpenAI SDKs",
}

SOFT_SKILL_MAPPING: dict[str, str] = {
    # notebook 01
    "Commuication": "Communication",
    "Comunication": "Communication",
    "Porblem Solving": "Problem Solving",
    # added after the audit
    "Strong analytical": "Analytical Skills",
    "logical thinking": "Logical Thinking",
}


def normalize_skill_list(value: str, mapping: dict[str, str]) -> str:
    """Split, map variants, drop empty entries and duplicates (order kept)."""
    skills = [mapping.get(s.strip(), s.strip()) for s in str(value).split(",")]
    return ", ".join(dict.fromkeys(s for s in skills if s))


def clean_jobs(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps to the raw job dataset."""
    df = raw.copy()
    df["qualification"] = df["qualification"].fillna("Not specified")

    for wrong, right in TECH_SKILLS_TEXT_FIXES.items():
        df["tech_skills"] = df["tech_skills"].str.replace(wrong, right, regex=False)
    df["tech_skills"] = df["tech_skills"].apply(normalize_skill_list, mapping=SKILL_MAPPING)
    df["soft_skills"] = df["soft_skills"].apply(normalize_skill_list, mapping=SOFT_SKILL_MAPPING)

    # The raw file reuses some IDs (190-194); renumber sequentially (notebook 01).
    df["id"] = range(1, len(df) + 1)

    df["job_desc_final"] = df["job_desc"].apply(lambda text: preprocess_text(text)[2])
    return df[OUTPUT_COLUMNS]


def main(raw_path: Path = RAW_JOBS_PATH, output_path: Path = JOBS_DATA_PATH) -> pd.DataFrame:
    raw = pd.read_csv(raw_path)
    clean = clean_jobs(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_path, index=False)
    print(f"Saved {len(clean)} jobs to {output_path}")
    return clean


if __name__ == "__main__":
    main()
