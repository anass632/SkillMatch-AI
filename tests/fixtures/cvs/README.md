# Evaluation CVs (fictional)

These CVs are **synthetic test fixtures** written for this project. Every name,
company, school and contact detail is invented. They are used to:

- test the full pipeline on several profiles (`tests/`), and
- run the proxy ranking evaluation (`python -m src.evaluation`).

`labels.json` gives, for each CV, the expected seniority level (matching the
dataset's `type` column: Internship / Junior / Senior) and a few *focus skills*
that define the profile. These labels were written by hand together with the
CVs, so the evaluation is a **proxy sanity check, not a benchmark**.
