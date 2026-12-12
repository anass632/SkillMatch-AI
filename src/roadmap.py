"""Personalized learning roadmap built from the candidate's best job matches."""

from collections import Counter
from collections.abc import Iterable

import pandas as pd

from src.recommendation import compute_skill_gap, priority_from_demand
from src.skill_catalog import STAGES, skill_info
from src.skill_extraction import split_skills

ROADMAP_COLUMNS = [
    "Stage", "Skill", "Category", "Needed by", "Market demand (%)",
    "Priority", "Description", "Official site",
]


def build_learning_roadmap(
    matched_jobs: pd.DataFrame,
    cv_skills: Iterable[str],
    df_jobs: pd.DataFrame,
) -> pd.DataFrame:
    """Missing skills of the best-matching jobs, ordered as a learning plan.

    Args:
        matched_jobs: the candidate's top-ranked jobs (e.g. top 20).
        cv_skills: skills detected in the CV.
        df_jobs: the full dataset, used for market demand.

    Returns:
        One row per missing skill, sorted by stage (Foundation ->
        Intermediate -> Advanced), then by how many of the matched jobs need
        it, then by market demand. "Needed by" reads "k / N matched jobs".
    """
    cv_skills = list(cv_skills)
    needed_by: Counter[str] = Counter()
    for skills in matched_jobs["tech_skills"]:
        needed_by.update(compute_skill_gap(split_skills(skills), cv_skills).missing)

    if not needed_by:
        return pd.DataFrame(columns=ROADMAP_COLUMNS)

    total_jobs = len(df_jobs)
    market: Counter[str] = Counter()
    for skills in df_jobs["tech_skills"]:
        for skill in set(split_skills(skills)):
            if skill in needed_by:
                market[skill] += 1

    rows = []
    for skill, count in needed_by.items():
        info = skill_info(skill)
        demand = market[skill] / total_jobs * 100
        rows.append({
            "Stage": info.stage,
            "Skill": skill,
            "Category": info.category,
            "_count": count,
            "Needed by": f"{count} / {len(matched_jobs)} matched jobs",
            "Market demand (%)": round(demand, 2),
            "Priority": priority_from_demand(demand),
            "Description": info.description,
            "Official site": info.url or "",
        })

    roadmap = pd.DataFrame(rows)
    roadmap["_stage"] = roadmap["Stage"].map({stage: i for i, stage in enumerate(STAGES)})
    roadmap = roadmap.sort_values(
        by=["_stage", "_count", "Market demand (%)", "Skill"],
        ascending=[True, False, False, True],
        kind="stable",
    )
    return roadmap[ROADMAP_COLUMNS].reset_index(drop=True)
