"""Loading and validation of the job offers dataset."""

from pathlib import Path

import pandas as pd

from src.config import JOBS_DATA_PATH, REQUIRED_JOB_COLUMNS
from src.skill_extraction import split_skills


class DatasetError(Exception):
    """Raised when the job dataset is missing or malformed."""


def load_jobs(path: Path = JOBS_DATA_PATH) -> pd.DataFrame:
    """Load the processed job dataset, keeping only the columns the app uses.

    Raises:
        DatasetError: if the file is missing, unreadable, empty or lacks
            required columns.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Job dataset not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as error:  # pandas raises several parser error types
        raise DatasetError(f"Could not read job dataset {path.name}: {error}") from error

    missing = [col for col in REQUIRED_JOB_COLUMNS if col not in df.columns]
    if missing:
        raise DatasetError(f"Job dataset is missing columns: {', '.join(missing)}")
    if df.empty:
        raise DatasetError("Job dataset is empty.")

    df = df[REQUIRED_JOB_COLUMNS].copy()
    df["job_desc_final"] = df["job_desc_final"].fillna("").astype(str)
    df["tech_skills"] = df["tech_skills"].fillna("").astype(str)
    return df


def get_all_skills(df_jobs: pd.DataFrame) -> set[str]:
    """Return the set of unique technical skills required across all jobs."""
    skills: set[str] = set()
    for value in df_jobs["tech_skills"].dropna():
        skills.update(split_skills(value))
    return skills
