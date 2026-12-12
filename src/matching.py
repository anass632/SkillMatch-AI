"""TF-IDF + cosine similarity job matching."""

from collections.abc import Iterable

import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import MATCH_WEIGHTS, TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE
from src.profile import level_fit
from src.skill_extraction import has_skill, split_skills

ALL = "All"


def build_tfidf(job_texts: Iterable[str]) -> tuple[TfidfVectorizer, spmatrix]:
    """Fit a TF-IDF vectorizer on the preprocessed job descriptions."""
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
    )
    matrix = vectorizer.fit_transform(list(job_texts))
    return vectorizer, matrix


def rank_jobs(
    cv_text_clean: str,
    vectorizer: TfidfVectorizer,
    job_matrix: spmatrix,
    df_jobs: pd.DataFrame,
) -> pd.DataFrame:
    """Score every job against the CV and sort by descending similarity.

    Returns a copy of ``df_jobs`` with a 'Similarity Score' column in [0, 1].
    """
    cv_vector = vectorizer.transform([cv_text_clean])
    scores = cosine_similarity(cv_vector, job_matrix).flatten()

    ranked = df_jobs.copy()
    ranked["Similarity Score"] = scores
    # Stable sort keeps the dataset order for equal scores (deterministic).
    return ranked.sort_values(by="Similarity Score", ascending=False, kind="stable")


def hybrid_rank(
    ranked_jobs: pd.DataFrame,
    cv_skills: Iterable[str],
    candidate_level: str | None,
    weights: dict[str, float] = MATCH_WEIGHTS,
) -> pd.DataFrame:
    """Re-rank jobs with a transparent weighted score.

    Adds the columns (all in [0, 1]):
      - Text Score:     TF-IDF similarity divided by the best similarity for
                        this CV (1.0 = closest description).
      - Skill Coverage: share of the job's required skills found in the CV.
      - Level Fit:      1 same level, 0.5 adjacent, 0 two levels apart.
      - Match Score:    weighted sum of the three, using ``weights``.

    ``ranked_jobs`` must come from :func:`rank_jobs` (has 'Similarity Score').
    """
    jobs = ranked_jobs.copy()
    best_similarity = jobs["Similarity Score"].max()
    jobs["Text Score"] = (
        jobs["Similarity Score"] / best_similarity if best_similarity > 0 else 0.0
    )

    cv_lower = {skill.lower() for skill in cv_skills}

    def coverage(skills: str) -> float:
        required = list(dict.fromkeys(split_skills(skills)))
        if not required:
            return 0.0
        return sum(has_skill(skill, cv_lower) for skill in required) / len(required)

    jobs["Skill Coverage"] = jobs["tech_skills"].apply(coverage)
    jobs["Level Fit"] = jobs["type"].astype(str).apply(lambda t: level_fit(candidate_level, t))
    jobs["Match Score"] = (
        weights["text"] * jobs["Text Score"]
        + weights["skills"] * jobs["Skill Coverage"]
        + weights["level"] * jobs["Level Fit"]
    )
    # Ties broken by raw text similarity, then dataset order (stable sort).
    return jobs.sort_values(
        by=["Match Score", "Similarity Score"], ascending=False, kind="stable"
    )


def filter_jobs(
    ranked_jobs: pd.DataFrame,
    job_type: str = ALL,
    experience: str = ALL,
    qualification: str = ALL,
) -> tuple[pd.DataFrame, bool]:
    """Apply the sidebar filters to ranked jobs.

    Returns:
        (filtered jobs, fallback_used). If no job matches the filters, all
        ranked jobs are returned and ``fallback_used`` is True.
    """
    filtered = ranked_jobs
    for column, value in (
        ("type", job_type),
        ("experience", experience),
        ("qualification", qualification),
    ):
        if value != ALL:
            filtered = filtered[filtered[column].astype(str) == value]

    if filtered.empty:
        return ranked_jobs, True
    return filtered, False
