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
MAX_CV_CHARS: int = 100_000      # ~10 dense pages; protects processing time
CV_CACHE_TTL_SECONDS: int = 900  # extracted CV text is kept in memory at most 15 min
CV_CACHE_MAX_ENTRIES: int = 32

# ---------------------------------------------------------------------------
# Matching model
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES: int = 1000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TOP_N_JOBS: int = 10
TOP_N_RECOMMENDATIONS: int = 5
ROADMAP_MATCHED_JOBS: int = 20      # learning roadmap uses the top 20 matches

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
}

# Dataset skills that mean "any one of these" (e.g. a job asking for
# "AWS/Azure" is satisfied by either cloud). Each alternative is also
# detected on its own in CVs. "CI/CD" is a single skill and is NOT listed.
COMPOSITE_SKILLS: dict[str, tuple[str, ...]] = {
    "TensorFlow/PyTorch": ("TensorFlow", "PyTorch"),
    "AWS/Azure": ("AWS", "Azure"),
    "Anthropic/OpenAI SDKs": ("Anthropic", "OpenAI"),
}

# ---------------------------------------------------------------------------
# Seniority
# ---------------------------------------------------------------------------
# Ordered levels, matching the dataset's `type` column.
LEVELS: tuple[str, ...] = ("Internship", "Junior", "Senior")
SENIOR_MIN_YEARS: float = 5.0   # dataset: Senior jobs ask for 5-10, 10-15, 15+ years
JUNIOR_MIN_YEARS: float = 1.0

# ---------------------------------------------------------------------------
# Hybrid match score  (weights sum to 1; chosen with src/evaluation.py)
# ---------------------------------------------------------------------------
MATCH_WEIGHTS: dict[str, float] = {"text": 0.5, "skills": 0.25, "level": 0.25}

# Demand (% of job offers requiring a skill) -> learning priority.
HIGH_PRIORITY_THRESHOLD: float = 30.0
MEDIUM_PRIORITY_THRESHOLD: float = 15.0
