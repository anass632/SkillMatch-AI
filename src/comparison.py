"""Side-by-side comparison of a few job offers against the candidate's CV."""

from collections.abc import Iterable

import pandas as pd

from src.recommendation import compute_skill_gap
from src.skill_extraction import has_skill, split_skills

HAVE = "✅ have"
MISSING = "❌ missing"
NOT_REQUIRED = "—"


def compare_jobs(jobs: pd.DataFrame, cv_skills: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare jobs (rows of a hybrid-ranked DataFrame) for one candidate.

    Returns:
        summary: one column per job ("#<id> <role>"), rows = key facts and
            score components.
        skills: one row per skill required by at least one of the jobs, one
            column per job (have / missing / not required), sorted with the
            skills required by the most jobs first.
    """
    cv_skills = list(cv_skills)
    cv_lower = {skill.lower() for skill in cv_skills}
    labels = [f"#{row['id']} {row['role']}" for _, row in jobs.iterrows()]

    summary_rows = {
        "Type": [], "Experience": [], "Qualification": [], "Match (%)": [],
        "Text Score": [], "Skill Coverage": [], "Level Fit": [], "Missing skills": [],
    }
    required_by_job: list[list[str]] = []
    for _, job in jobs.iterrows():
        required = list(dict.fromkeys(split_skills(job["tech_skills"])))
        required_by_job.append(required)
        gap = compute_skill_gap(required, cv_skills)
        summary_rows["Type"].append(job["type"])
        summary_rows["Experience"].append(job["experience"])
        summary_rows["Qualification"].append(job["qualification"])
        summary_rows["Match (%)"].append(f"{job['Match Score'] * 100:.1f}")
        summary_rows["Text Score"].append(f"{job['Text Score']:.2f}")
        summary_rows["Skill Coverage"].append(f"{gap.coverage:.0f}% ({len(gap.matched)}/{len(gap.required)})")
        summary_rows["Level Fit"].append(f"{job['Level Fit']:.1f}")
        summary_rows["Missing skills"].append(str(len(gap.missing)))  # all text: Arrow-safe
    summary = pd.DataFrame(summary_rows, index=labels).T

    all_skills = list(dict.fromkeys(s for required in required_by_job for s in required))
    matrix = {
        label: [
            (HAVE if has_skill(skill, cv_lower) else MISSING) if skill in required else NOT_REQUIRED
            for skill in all_skills
        ]
        for label, required in zip(labels, required_by_job)
    }
    skills = pd.DataFrame(matrix, index=all_skills)
    skills.index.name = "Skill"
    required_count = (skills != NOT_REQUIRED).sum(axis=1)
    order = sorted(all_skills, key=lambda s: (-required_count[s], s.lower()))
    return summary, skills.loc[order]
