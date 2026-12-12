"""Central configuration: paths, model parameters and business thresholds."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
JOBS_DATA_PATH: Path = DATA_DIR / "processed" / "job_descriptions_clean.csv"
SAMPLE_CV_PATH: Path = DATA_DIR / "raw" / "cv" / "sample_cv.pdf"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# Columns the application needs from the processed dataset. The CSV also
# contains intermediate preprocessing columns that the app never uses.
REQUIRED_JOB_COLUMNS: list[str] = [
    "id",
    "role",
    "type",
    "job_desc",
    "qualification",
    "experience",
    "tech_skills",
    "soft_skills",
    "job_desc_final",
]

# ---------------------------------------------------------------------------
# CV upload
# ---------------------------------------------------------------------------
MAX_CV_SIZE_MB: int = 5          # keep in sync with .streamlit/config.toml
MAX_CV_PAGES: int = 10

# ---------------------------------------------------------------------------
# Matching model
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES: int = 1000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TOP_N_JOBS: int = 10
TOP_N_RECOMMENDATIONS: int = 5

# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
# Text found in a CV  ->  canonical skill name used in the job dataset.
SKILL_ALIASES: dict[str, str] = {
    "machine learning": "ML",
    "github": "GitHub",
    "huggingface": "Hugging Face",
    "hugging face": "Hugging Face",
    "prompt engineering": "Prompt Engineering",
    "langchain": "LangChain",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "apis": "API",
    "tensorflow": "TensorFlow/PyTorch",
    "pytorch": "TensorFlow/PyTorch",
}

# Demand (% of job offers requiring a skill) -> learning priority.
HIGH_PRIORITY_THRESHOLD: float = 30.0
MEDIUM_PRIORITY_THRESHOLD: float = 15.0
