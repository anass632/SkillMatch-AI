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


# ---------------------------------------------------------------------------
# Candidate profile summary
# ---------------------------------------------------------------------------

_EDUCATION_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("PhD", re.compile(r"\b(ph\.?d|doctorate)\b", re.IGNORECASE)),
    ("Master's degree", re.compile(r"\b(master'?s?|mast[eè]re|m\.?sc)\b", re.IGNORECASE)),
    ("Engineering degree", re.compile(r"\b(engineering degree|engineer(?:ing)? diploma|dipl[oô]me d'ing[ée]nieur|cycle ing[ée]nieur)\b", re.IGNORECASE)),
    ("Bachelor's degree", re.compile(r"\b(bachelor'?s?|licence|b\.?sc)\b", re.IGNORECASE)),
)

STRENGTH_MIN_DEMAND = 20.0  # % of job offers


@dataclass(frozen=True)
class CandidateProfile:
    level: LevelEstimate
    education: list[str]
    skills_by_category: dict[str, list[str]]
    focus_area: str | None
    market_strengths: list[tuple[str, float]]   # (skill, % of jobs requiring it)
    summary: str


def detect_education(text: str) -> list[str]:
    """Degrees mentioned in the CV, highest first."""
    return [label for label, pattern in _EDUCATION_PATTERNS if pattern.search(text)]


def build_candidate_profile(
    text: str,
    cv_skills: list[str],
    skill_demand_pct: dict[str, float],
) -> CandidateProfile:
    """Summarize a CV: level, education, skills by category, strengths.

    Args:
        text: raw CV text.
        cv_skills: skills detected in the CV.
        skill_demand_pct: share (%) of job offers requiring each dataset skill.
    """
    # Local import keeps profile.py usable without the catalog at import time.
    from src.skill_catalog import CATEGORIES, OTHER, skill_info

    level = estimate_level(text)
    education = detect_education(text)

    by_category: dict[str, list[str]] = {}
    for skill in cv_skills:
        by_category.setdefault(skill_info(skill).category, []).append(skill)
    by_category = {c: sorted(by_category[c]) for c in CATEGORIES if c in by_category}

    ranked_categories = sorted(
        (c for c in by_category if c != OTHER),
        key=lambda c: (-len(by_category[c]), CATEGORIES.index(c)),
    )
    focus_area = ranked_categories[0] if ranked_categories else None

    # Dataset skills the CV satisfies (composites such as "AWS/Azure" count
    # when either alternative is present) and that many jobs require.
    from src.skill_extraction import has_skill

    cv_lower = {skill.lower() for skill in cv_skills}
    strengths = sorted(
        ((skill, demand) for skill, demand in skill_demand_pct.items()
         if demand >= STRENGTH_MIN_DEMAND and has_skill(skill, cv_lower)),
        key=lambda item: (-item[1], item[0]),
    )

    parts = []
    parts.append(f"{level.level} profile" if level.level else "Profile with undetermined seniority")
    if education:
        degree = education[0] if education[0] == "PhD" else education[0].lower()
        article = "an" if degree[0].lower() in "aeiou" else "a"
        parts[-1] += f" with {article} {degree}"
    if focus_area:
        parts.append(f"strongest area: {focus_area} ({len(by_category[focus_area])} skills)")
    if strengths:
        names = ", ".join(skill for skill, _ in strengths[:5])
        parts.append(f"in-demand skills: {names}")
    summary = "; ".join(parts) + "."

    return CandidateProfile(level, education, by_category, focus_area, strengths, summary)
