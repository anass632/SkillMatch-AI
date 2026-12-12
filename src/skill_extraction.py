"""Detection of technical skills in CV text."""

import re
from collections.abc import Iterable
from functools import lru_cache

from src.config import SKILL_ALIASES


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
) -> list[str]:
    """Return the sorted list of known skills (and alias targets) found in a CV."""
    search_text = normalize_for_search(cv_text)
    found = {skill for skill in known_skills if skill_in_text(skill, search_text)}
    for alias, canonical in aliases.items():
        if skill_in_text(alias, search_text):
            found.add(canonical)
    return sorted(found)
