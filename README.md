# SkillMatch AI

**Match a CV to AI job offers, explain every match, and turn the skill gap into a learning plan.**

SkillMatch AI is a Streamlit web application that reads a CV (PDF), ranks 210 AI Engineer / AI Developer
job offers with a transparent hybrid score (TF-IDF text similarity + skill coverage + seniority fit),
shows *why* each job matches, and recommends which missing skills to learn first.
Everything runs locally: no paid API, no external model, and the CV is never written to disk.

![SkillMatch AI](docs/screenshots/matches.png)

---

## Table of contents

- [Problem and objectives](#problem-and-objectives)
- [Features](#features)
- [How it works](#how-it-works)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Screenshots](#screenshots)
- [Security and privacy](#security-and-privacy)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

---

## Problem and objectives

Junior candidates applying to AI roles face two questions: *which offers actually fit my profile?* and
*what should I learn next to qualify for more of them?* Job descriptions are long and heterogeneous, and
keyword search ignores seniority.

Objectives:

1. Extract and clean the text of a CV and of job descriptions with a reproducible NLP pipeline.
2. Rank job offers for a CV with a method that is **explainable**, not a black box.
3. Measure the skill gap against the best jobs and against the whole market.
4. Produce a prioritized learning roadmap and an exportable report.
5. Keep the project reliable: validated inputs, automated tests, measured performance.

## Features

| Area | What the app does |
|---|---|
| **CV upload** | PDF only, validated in memory: size (≤ 5 MB), pages (≤ 10), real PDF header, corrupted / encrypted / scanned (no text) files rejected with a clear message. |
| **Job matching** | Top 10 jobs ranked by a hybrid *Match Score*, or by plain TF-IDF similarity (selectable). Filters by job type, experience and qualification. |
| **Explanations** | Stacked chart of the three score components per job; for any job: text similarity, skill coverage, level fit, skills you have and skills to acquire. |
| **Job comparison** | 2–3 jobs side by side: score breakdown and a have / missing skill matrix. |
| **Candidate profile** | Detected seniority (with the reason), education, skills grouped by category, most in-demand skills. Level can be overridden. |
| **Skill gap** | Against the best job and against the 61 skills of the whole dataset. |
| **Learning roadmap** | Skills missing from the 20 best matches, ordered Foundation → Intermediate → Advanced and by how many of those jobs need them, with official links. |
| **Market insights** | Demand (% of job offers) and priority for each missing skill, top 5 skills to improve. |
| **Exports** | PDF report (profile, top 10 with breakdown, skill gap, recommendations, roadmap) and CSV files. |

## How it works

```mermaid
flowchart LR
    A[CV PDF] --> B[Validation & text extraction<br/>PyMuPDF, in memory]
    B --> C[Preprocessing<br/>contacts removed, lowercase,<br/>stop words, lemmatization]
    B --> D[Skill extraction<br/>61 dataset skills + aliases]
    B --> E[Seniority estimate<br/>years / title keywords]
    J[(210 job offers)] --> P[prepare_data.py<br/>cleaning + same preprocessing]
    P --> T[TF-IDF 1-2 grams<br/>1000 features]
    C --> S[Cosine similarity]
    T --> S
    S --> H[Hybrid Match Score]
    D --> H
    E --> H
    H --> R[Top 10, explanations,<br/>skill gap, roadmap, PDF]
```

**Hybrid Match Score** (all components in [0, 1]):

```
Match = 0.50 × Text Score      TF-IDF similarity / best similarity for this CV
      + 0.25 × Skill Coverage   share of the job's required skills found in the CV
      + 0.25 × Level Fit        1 same level, 0.5 adjacent, 0 two levels apart
```

Composite requirements such as `AWS/Azure` or `TensorFlow/PyTorch` are satisfied by either alternative.
The score ranks jobs for one candidate; it is **not** a probability of being hired.

**Why TF-IDF and not a neural embedding model?** The dataset is small (210 offers, two job titles), the
vocabulary is technical, and the project must run offline on modest hardware. TF-IDF is fast (≈ 3 ms per CV),
deterministic and explainable. The measured weakness of pure TF-IDF was seniority, not vocabulary, so it was
fixed with an explicit, explainable factor rather than a heavier model.

## Results

### Ranking quality (proxy evaluation)

There is no ground-truth "relevant jobs" list for this dataset, so ranking is evaluated on **9 fictional CVs**
(intern / junior / senior; LLM, data, ML, MLOps, full-stack and .NET profiles — see `tests/fixtures/cvs/`)
labelled with an expected level and a few *focus skills*. Run it with `python -m src.evaluation`.

| Mean over 9 CVs | TF-IDF only | Hybrid (0.5 / 0.25 / 0.25) | Hybrid, leave-one-out weights |
|---|---|---|---|
| **Level@10** — share of the top 10 at the CV's level | 0.39 | **0.76** | 0.74 |
| **Focus@10** — share of the top 10 requiring ≥ 2 focus skills | 0.83 | **0.86** | 0.77 |
| **Coverage@1** — skill coverage of the #1 job | 0.53 | **0.64** | 0.70 |

How to read it honestly:

- The labels were written together with the CVs: this compares methods on the same data; it is not a benchmark.
- Level@10 and Coverage@1 are partly optimized by the level and skill weights themselves; Focus@10 is the least
  circular signal, and the chosen weights keep it at least at the TF-IDF level on the full set.
- With weights re-selected on 8 CVs and tested on the 9th (leave-one-out), the hybrid score still clearly
  improves seniority and skill coverage but loses a little profile relevance (0.83 → 0.77).

### Example: the sample CV (`data/raw/cv/sample_cv.pdf`, a fictional AI/ML intern)

| | TF-IDF only | Hybrid |
|---|---|---|
| Top 10 by level | 1 internship, 7 junior, 2 senior | **8 internships, 2 junior** |
| Best job | #42 (Junior), similarity 0.364 | #135 (Internship), match 92.8 % |
| Skill coverage of best job | 47.6 % | 88.9 % |

### Performance (measured on the development machine, WSL2)

| Step | Time |
|---|---|
| Load processed dataset (best of 5) | 1.3 ms (was 3.6 ms before the dataset was slimmed from 20 to 10 columns) |
| Fit TF-IDF on 210 jobs (cached once per server) | ≈ 35 ms |
| PDF text extraction (1-page CV) | ≈ 3 ms |
| CV preprocessing / ranking / skill extraction | ≈ 1 ms / 3 ms / 2 ms |
| PDF report generation (only on click) | ≈ 12 ms |
| First app run (dominated by Python imports) | ≈ 8 s; later interactions ≈ 0.1 s |

## Installation

Requirements: **Python 3.12** (tested), `pip`, and internet access on first run (NLTK downloads the
WordNet data automatically if it is missing).

```bash
git clone <your-repository-url> SkillMatch-AI
cd SkillMatch-AI

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt   # app
pip install -r requirements-dev.txt   # optional: Jupyter + matplotlib for the notebooks
```

## Usage

```bash
python run.py                      # opens http://localhost:8501
# equivalent: streamlit run app/main.py
```

Then upload a CV (try `data/raw/cv/sample_cv.pdf`). Use the sidebar to filter jobs, switch the ranking
method or set your level manually.

Other commands:

```bash
python -m src.prepare_data   # rebuild data/processed/job_descriptions_clean.csv from the raw dataset
python -m src.evaluation     # proxy ranking evaluation (TF-IDF vs hybrid, weight grid)
```

## Testing

The test suite uses only the standard library (`unittest`) and Streamlit's built-in `AppTest`.

```bash
python -m unittest discover -s tests -t .          # 132 tests, about 15-20 s
python -m unittest tests.test_cv_parser -v          # one module
```

| Test module | Covers |
|---|---|
| `test_cv_parser` | valid, multi-page, two-column PDFs; empty, non-PDF, corrupted, truncated, blank, scanned, encrypted, oversized, too many pages, too much text; logs never contain CV content |
| `test_data` | dataset integrity (columns, missing values, IDs, categories, skills), reproducibility from the raw file |
| `test_preprocessing_and_skills` | cleaning, protected technical terms, contact removal, whole-word skill matching (`R`, `C`, `C++`, `C#`, `CI/CD`, `.NET`), aliases |
| `test_matching_and_recommendation` | TF-IDF, score bounds, ranking order, filters and fallback, skill gap, demand, end-to-end regression on the sample CV |
| `test_profile_and_hybrid` | seniority estimation, composite skills, hybrid score, evaluation regression guard |
| `test_features` | skill catalog, roadmap, candidate profile, job comparison, extended PDF report |
| `test_reporting`, `test_charts` | PDF / CSV content and escaping, chart structure and colors |
| `test_app` | the Streamlit app: empty state, error states, KPIs, tabs, filters, ranking modes, level override, job details, comparison, roadmap, downloads, no server-side writes, every fixture CV |

## Project structure

```text
SkillMatch-AI/
├── app/
│   ├── main.py            Streamlit UI (layout, caching, interaction only)
│   ├── charts.py          Plotly charts
│   └── ui.py              CSS and small HTML helpers
├── src/
│   ├── config.py          paths, limits, weights, aliases
│   ├── data_loader.py     load + validate the job dataset
│   ├── prepare_data.py    raw -> processed dataset (reproducible)
│   ├── cv_parser.py       safe PDF text extraction
│   ├── preprocessing.py   shared text cleaning
│   ├── skill_extraction.py
│   ├── skill_catalog.py   category / stage / official site for every skill
│   ├── profile.py         seniority, education, candidate profile
│   ├── matching.py        TF-IDF, hybrid ranking, filters
│   ├── recommendation.py  skill gap, market demand, priorities
│   ├── roadmap.py         learning roadmap
│   ├── comparison.py      job comparison tables
│   ├── reporting.py       PDF report
│   └── evaluation.py      proxy ranking evaluation
├── data/
│   ├── raw/               Job_descriptions.csv, cv/sample_cv.pdf (fictional)
│   └── processed/         job_descriptions_clean.csv (+ notebook outputs)
├── notebooks/             01 data exploration & cleaning, 02 CV matching prototype
├── tests/                 unittest suite + fictional evaluation CVs (tests/fixtures/cvs)
├── .streamlit/config.toml theme and upload limit
├── requirements.txt       runtime dependencies (pinned)
├── requirements-dev.txt   notebook tools
└── run.py                 launcher
```

## Screenshots

All screenshots use the fictional sample CV (`data/raw/cv/sample_cv.pdf`).

| | |
|---|---|
| ![Matches](docs/screenshots/matches.png) | ![Job details and comparison](docs/screenshots/job-details.png) |
| Key figures and top matches with score breakdown | Job details and side-by-side comparison |
| ![Profile](docs/screenshots/profile.png) | ![Skill gap](docs/screenshots/skill-gap.png) |
| Candidate profile | Skill gap: best job and whole market |
| ![Roadmap](docs/screenshots/roadmap.png) | ![Market insights](docs/screenshots/market.png) |
| Learning roadmap | Top skills to improve and demand chart |
| ![Market table](docs/screenshots/market-table.png) | ![Export](docs/screenshots/export.png) |
| Missing-skill demand table | PDF and CSV downloads |

## Security and privacy

- Uploaded CVs are processed **in memory** and never written to disk; the extracted text is cached in server
  memory for at most 15 minutes (`CV_CACHE_TTL_SECONDS`).
- Uploads are limited to 5 MB (`.streamlit/config.toml`), 10 pages and 100,000 characters, and must start with a
  PDF header. Encrypted, corrupted and image-only PDFs are rejected with a message.
- E-mail addresses, phone numbers and profile URLs are removed before text matching. Logs contain only the
  rejection reason, never CV content or file names.
- All HTML built by the app escapes dynamic values; user-supplied file names are shown as inline code.
- No secrets or API keys are used. `.env` and `.streamlit/secrets.toml` are git-ignored.
- Dependencies: the 162 packages of the development environment were checked against the
  [OSV](https://osv.dev) vulnerability database (December 2026): no known vulnerabilities. Re-check regularly,
  e.g. with `pip-audit`.

## Limitations

- **Dataset**: 210 offers, all from 2026, only two job titles (AI Engineer / AI Developer) and three levels.
  Role recommendation is therefore not meaningful, and results reflect this dataset only.
- **Evaluation**: a proxy on 9 hand-labelled fictional CVs, not a user study or a labelled benchmark.
- **Skill detection** is dictionary-based (61 dataset skills + aliases): skills written differently or not in
  the dataset are missed; a skill listed in a CV is not proof of proficiency.
- **Seniority estimation** relies on explicit "N years" statements and title keywords; it can be overridden
  in the sidebar.
- **Text-based PDFs only**: scanned CVs are rejected (no OCR). English CVs work best (English stop words and
  lemmatizer).
- Learning stages in the roadmap are indicative, hand-assigned labels.

## Future improvements

- Collect real relevance judgements (e.g. recruiter feedback) to evaluate and tune the ranking properly.
- Optional semantic similarity (sentence embeddings) compared against TF-IDF on that labelled data.
- Larger, regularly updated job dataset with more roles and locations; then role recommendation.
- OCR for scanned CVs and French-language support.
- Section-aware CV parsing (education, experience dates) for a more precise seniority estimate.

---

*The sample CV and the evaluation CVs are fictional and were created for testing only.*
