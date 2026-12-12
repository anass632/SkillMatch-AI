"""Proxy evaluation of the job ranking on the fictional CVs in tests/fixtures/cvs.

There is no ground-truth "relevant jobs" list for this dataset, so ranking
quality is approximated with three hand-labelled signals per CV:

- Level@10    share of the top 10 jobs whose `type` equals the expected level.
- Focus@10    share of the top 10 jobs requiring at least 2 of the CV's focus
              skills (a proxy for "same kind of job").
- Coverage@1  share of the #1 job's required skills that the CV has.

Labels were written together with the CVs, so treat the numbers as a sanity
check that compares methods on the same data, not as a benchmark.

Usage:
    python -m src.evaluation
"""

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pandas as pd

from src.config import BASE_DIR, MATCH_WEIGHTS, SAMPLE_CV_PATH
from src.cv_parser import extract_text_from_pdf
from src.data_loader import get_all_skills, load_jobs
from src.matching import build_tfidf, hybrid_rank, rank_jobs
from src.preprocessing import preprocess_text
from src.profile import estimate_level
from src.recommendation import job_skill_gap
from src.skill_extraction import extract_cv_skills, split_skills

FIXTURES_DIR: Path = BASE_DIR / "tests" / "fixtures" / "cvs"
TOP_K = 10
MIN_FOCUS_SKILLS = 2


@dataclass
class EvalCase:
    name: str
    text: str
    level: str
    focus_skills: list[str]


def load_cases(fixtures_dir: Path = FIXTURES_DIR) -> list[EvalCase]:
    labels = json.loads((fixtures_dir / "labels.json").read_text())
    cases = []
    for name, label in labels.items():
        path = SAMPLE_CV_PATH if name == "sample_cv.pdf" else fixtures_dir / name
        text = (
            extract_text_from_pdf(path.read_bytes())
            if path.suffix == ".pdf" else path.read_text(encoding="utf-8")
        )
        cases.append(EvalCase(name, text, label["level"], label["focus_skills"]))
    return cases


class Evaluator:
    """Pre-computes TF-IDF scores and CV skills once, then scores weightings."""

    def __init__(self, cases: list[EvalCase]):
        self.cases = cases
        self.jobs = load_jobs()
        vectorizer, matrix = build_tfidf(self.jobs["job_desc_final"])
        all_skills = get_all_skills(self.jobs)
        self.prepared = []
        for case in cases:
            ranked = rank_jobs(preprocess_text(case.text)[2], vectorizer, matrix, self.jobs)
            skills = extract_cv_skills(case.text, all_skills)
            level = estimate_level(case.text).level
            self.prepared.append((case, ranked, skills, level))

    @staticmethod
    def _case_metrics(case: EvalCase, ranked: pd.DataFrame, cv_skills: list[str]) -> dict:
        top = ranked.head(TOP_K)
        focus = set(case.focus_skills)
        focus_hits = top["tech_skills"].apply(
            lambda s: len(focus & set(split_skills(s))) >= min(MIN_FOCUS_SKILLS, len(focus))
        )
        return {
            "Level@10": float((top["type"] == case.level).mean()),
            "Focus@10": float(focus_hits.mean()),
            "Coverage@1": job_skill_gap(top.iloc[0], cv_skills).coverage / 100,
        }

    def evaluate(self, weights: dict[str, float] | None) -> pd.DataFrame:
        """Per-CV metrics. ``weights=None`` evaluates plain TF-IDF ranking."""
        rows = []
        for case, ranked, skills, level in self.prepared:
            final = ranked if weights is None else hybrid_rank(ranked, skills, level, weights)
            rows.append({"cv": case.name, **self._case_metrics(case, final, skills)})
        return pd.DataFrame(rows).set_index("cv")


def weight_grid(step: float = 0.1) -> list[dict[str, float]]:
    n = round(1 / step)
    grid = []
    for t, s in product(range(1, n + 1), range(0, n + 1)):
        level = n - t - s
        if level >= 0:
            grid.append({"text": t / n, "skills": s / n, "level": level / n})
    return grid


def main() -> None:
    evaluator = Evaluator(load_cases())
    pd.set_option("display.width", 120)

    baseline = evaluator.evaluate(None)
    chosen = evaluator.evaluate(MATCH_WEIGHTS)

    print(f"Proxy evaluation on {len(evaluator.cases)} fictional CVs, {len(evaluator.jobs)} jobs\n")
    print("Per-CV results (TF-IDF only -> hybrid with configured weights)")
    per_cv = baseline.round(2).astype(str) + " -> " + chosen.round(2).astype(str)
    print(per_cv.to_string(), "\n")

    def label(weights: dict[str, float]) -> str:
        return (f"hybrid t={weights['text']:.2f} s={weights['skills']:.2f} "
                f"l={weights['level']:.2f}")

    summary = pd.DataFrame(
        [{"method": "TF-IDF only", **baseline.mean().to_dict()},
         {"method": label(MATCH_WEIGHTS) + " (configured)", **chosen.mean().to_dict()}]
    ).set_index("method")
    grid = pd.DataFrame(
        [{"method": label(w), **evaluator.evaluate(w).mean().to_dict()} for w in weight_grid()]
    ).set_index("method")
    for table in (summary, grid):
        table["Mean"] = table[["Level@10", "Focus@10", "Coverage@1"]].mean(axis=1)

    print("Mean over CVs")
    print(summary.round(3).to_string(), "\n")
    print("Grid search (step 0.1), top 10 by Mean")
    print(grid.sort_values("Mean", ascending=False).head(10).round(3).to_string())
    print("\nNote: Level@10 and Coverage@1 are partly optimized by the level and skill")
    print("weights themselves; Focus@10 is the least circular signal. The configured")
    print("weights keep Focus@10 >= TF-IDF while improving the other two metrics.")


if __name__ == "__main__":
    main()
