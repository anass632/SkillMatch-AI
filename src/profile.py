"""Rule-based estimation of a candidate's seniority level from CV text.

The estimate is deliberately simple and explainable: it uses explicit
"N years" statements and a few title keywords. The UI lets the user
override it.
"""

import re
from dataclasses import dataclass

from src.config import JUNIOR_MIN_YEARS, LEVELS, SENIOR_MIN_YEARS

# "8 years", "10+ years", "1.5 years", "2 yrs" (but not "4-year degree").
_YEARS_RE = re.compile(r"\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)
_SENIOR_RE = re.compile(r"\b(senior|lead|principal|staff|architect|head of)\b", re.IGNORECASE)
_JUNIOR_RE = re.compile(r"\b(junior|entry[- ]level|graduate engineer)\b", re.IGNORECASE)
_STUDENT_RE = re.compile(
    r"\b(student|intern|internship|final[- ]year|expected)\b", re.IGNORECASE
)
HEADLINE_CHARS = 400  # title keywords are only trusted near the top of the CV


@dataclass(frozen=True)
class LevelEstimate:
    level: str | None          # one of LEVELS, or None when unknown
    years: float | None        # largest explicit "N years" found
    reason: str


def _years_text(years: float) -> str:
    return f"{years:g} year{'' if years == 1 else 's'} of experience mentioned"


def estimate_years_of_experience(text: str) -> float | None:
    """Largest explicit number of years mentioned (None if none)."""
    values = [float(match) for match in _YEARS_RE.findall(text)]
    return max(values) if values else None


def estimate_level(text: str) -> LevelEstimate:
    """Estimate Internship / Junior / Senior from CV text."""
    years = estimate_years_of_experience(text)
    headline = text[:HEADLINE_CHARS]

    if years is not None and years >= SENIOR_MIN_YEARS:
        return LevelEstimate("Senior", years, _years_text(years))
    if _SENIOR_RE.search(headline):
        keyword = _SENIOR_RE.search(headline).group(0)
        return LevelEstimate("Senior", years, f'title contains "{keyword}"')
    if years is not None and years >= JUNIOR_MIN_YEARS:
        return LevelEstimate("Junior", years, _years_text(years))
    if _JUNIOR_RE.search(headline):
        keyword = _JUNIOR_RE.search(headline).group(0)
        return LevelEstimate("Junior", years, f'title contains "{keyword}"')
    if _STUDENT_RE.search(text):
        keyword = _STUDENT_RE.search(text).group(0)
        return LevelEstimate("Internship", years, f'student/intern profile ("{keyword}")')
    if years is not None:
        return LevelEstimate("Junior", years, _years_text(years))
    return LevelEstimate(None, None, "no experience information found")


def level_fit(candidate_level: str | None, job_level: str) -> float:
    """1.0 same level, 0.5 adjacent level, 0.0 two levels apart.

    Returns 0.5 for every job when the candidate level is unknown, so the
    factor then has no effect on the ranking.
    """
    if candidate_level not in LEVELS or job_level not in LEVELS:
        return 0.5
    distance = abs(LEVELS.index(candidate_level) - LEVELS.index(job_level))
    return {0: 1.0, 1: 0.5}.get(distance, 0.0)
