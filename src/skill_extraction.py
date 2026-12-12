"""Detection of technical skills in CV text."""

import re
from collections.abc import Iterable
from functools import lru_cache

from src.config import COMPOSITE_SKILLS, SKILL_ALIASES


def split_skills(skills: str) -> list[str]:
    """Split a comma-separated skills string, dropping empty entries."""
    return [skill.strip() for skill in str(skills).split(",") if skill.strip()]


@lru_cache(maxsize=512)
def _skill_pattern(skill: str) -> re.Pattern:
    # Whole-word match: 'R' must not match inside "python", and 'C' must not
    # match "C++" or "C#".
    return re.compile(
        r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9+#])"
    )


def normalize_for_search(text: str) -> str:
    """Lowercase and collapse whitespace so that multi-word skills match."""
    return " ".join(text.lower().split())


def skill_in_text(skill: str, normalized_text: str) -> bool:
    """Return True if ``skill`` appears as a whole word in ``normalized_text``.

    ``normalized_text`` must already be lowercased (see normalize_for_search).
    """
    return _skill_pattern(skill).search(normalized_text) is not None


def extract_cv_skills(
    cv_text: str,
    known_skills: Iterable[str],
    aliases: dict[str, str] = SKILL_ALIASES,
    composites: dict[str, tuple[str, ...]] = COMPOSITE_SKILLS,
) -> list[str]:
    """Return the sorted list of skills found in a CV.

    Searches the known dataset skills, the individual alternatives of
    composite skills (e.g. "TensorFlow" for "TensorFlow/PyTorch") and the
    alias table.
    """
    search_text = normalize_for_search(cv_text)
    candidates = set(known_skills)
    for alternatives in composites.values():
        candidates.update(alternatives)
    found = {skill for skill in candidates if skill_in_text(skill, search_text)}
    for alias, canonical in aliases.items():
        if skill_in_text(alias, search_text):
            found.add(canonical)
    return sorted(found)


def has_skill(
    required_skill: str,
    cv_skills_lower: set[str],
    composites: dict[str, tuple[str, ...]] = COMPOSITE_SKILLS,
) -> bool:
    """True if the CV satisfies ``required_skill``.

    A composite skill such as "AWS/Azure" is satisfied by either alternative.
    ``cv_skills_lower`` must contain lowercased skill names.
    """
    if required_skill.lower() in cv_skills_lower:
        return True
    return any(alt.lower() in cv_skills_lower for alt in composites.get(required_skill, ()))
