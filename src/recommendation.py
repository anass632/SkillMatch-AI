"""Skill gap analysis and skill recommendations based on market demand."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from src.config import HIGH_PRIORITY_THRESHOLD, MEDIUM_PRIORITY_THRESHOLD
from src.skill_extraction import has_skill, split_skills


@dataclass(frozen=True)
class SkillGap:
    """Result of comparing CV skills with a list of required skills."""

    required: list[str]
    matched: list[str]
    missing: list[str]

    @property
    def coverage(self) -> float:
        """Percentage of required skills present in the CV (0 if none required)."""
        if not self.required:
            return 0.0
        return len(self.matched) / len(self.required) * 100


def compute_skill_gap(required_skills: Iterable[str], cv_skills: Iterable[str]) -> SkillGap:
    """Compare required skills with CV skills.

    Case-insensitive, order kept; composite skills ("AWS/Azure") are matched
    by either alternative.
    """
    required = list(dict.fromkeys(required_skills))  # dedupe, keep order
    cv_lower = {skill.lower() for skill in cv_skills}
    matched = [skill for skill in required if has_skill(skill, cv_lower)]
    missing = [skill for skill in required if not has_skill(skill, cv_lower)]
    return SkillGap(required=required, matched=matched, missing=missing)


def job_skill_gap(job: pd.Series, cv_skills: Iterable[str]) -> SkillGap:
    """Skill gap between a CV and one job offer."""
    return compute_skill_gap(split_skills(job["tech_skills"]), cv_skills)


def priority_from_demand(demand: float) -> str:
    """Map a demand percentage to a High / Medium / Low priority."""
    if demand >= HIGH_PRIORITY_THRESHOLD:
        return "High"
    if demand >= MEDIUM_PRIORITY_THRESHOLD:
        return "Medium"
    return "Low"


def skill_demand(df_jobs: pd.DataFrame, skills: Iterable[str]) -> pd.DataFrame:
    """Rank skills by the share of job offers that require them.

    Returns a DataFrame with columns Skill, Demand (%), Priority, sorted by
    descending demand. Each job counts at most once per skill.
    """
    target = set(skills)
    counter: Counter[str] = Counter()
    for value in df_jobs["tech_skills"].dropna():
        for skill in set(split_skills(value)):
            if skill in target:
                counter[skill] += 1

    total_jobs = len(df_jobs)
    demand_df = pd.DataFrame({
        "Skill": list(counter.keys()),
        "Demand (%)": [count / total_jobs * 100 for count in counter.values()],
    })
    # Ties are broken alphabetically so the ranking is reproducible
    # (set iteration order varies between Python processes).
    demand_df = demand_df.sort_values(
        by=["Demand (%)", "Skill"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    demand_df["Priority"] = demand_df["Demand (%)"].apply(priority_from_demand)
    return demand_df
