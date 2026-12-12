"""TF-IDF + cosine similarity job matching."""

from collections.abc import Iterable

import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE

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
