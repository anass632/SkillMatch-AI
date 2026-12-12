"""SkillMatch AI - Streamlit user interface.

Business logic lives in the ``src`` package; this file only handles layout,
caching and user interaction. Charts are in app/charts.py and small HTML
helpers in app/ui.py.

Run with:  streamlit run app/main.py
"""

import sys
from functools import partial
from pathlib import Path

# Make the project root importable when launched via `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.charts import demand_chart, match_breakdown_chart, similarity_chart  # noqa: E402
from app.ui import hero, info_cards, inject_css, meter, skill_chips  # noqa: E402
from src.comparison import compare_jobs  # noqa: E402
from src.config import (  # noqa: E402
    CV_CACHE_MAX_ENTRIES,
    CV_CACHE_TTL_SECONDS,
    LEVELS,
    MATCH_WEIGHTS,
    MAX_CV_SIZE_MB,
    ROADMAP_MATCHED_JOBS,
    TOP_N_JOBS,
    TOP_N_RECOMMENDATIONS,
)
from src.cv_parser import CVParsingError, extract_text_from_pdf  # noqa: E402
from src.data_loader import DatasetError, get_all_skills, load_jobs  # noqa: E402
from src.matching import ALL, build_tfidf, filter_jobs, hybrid_rank, rank_jobs  # noqa: E402
from src.preprocessing import preprocess_text  # noqa: E402
from src.profile import build_candidate_profile, estimate_level  # noqa: E402
from src.recommendation import compute_skill_gap, job_skill_gap, skill_demand  # noqa: E402
from src.reporting import generate_pdf_report  # noqa: E402
from src.roadmap import build_learning_roadmap  # noqa: E402
from src.skill_extraction import extract_cv_skills  # noqa: E402

HYBRID_MODE = "Hybrid match (recommended)"
TEXT_MODE = "Text similarity only"
AUTO_LEVEL = "Auto-detect from CV"

st.set_page_config(page_title="SkillMatch AI", page_icon="🎯", layout="wide")


# ==============================
# CACHED RESOURCES
# ==============================

@st.cache_data(show_spinner=False)
def cached_jobs() -> pd.DataFrame:
    return load_jobs()


@st.cache_resource(show_spinner=False)
def cached_tfidf(job_texts: tuple[str, ...]):
    return build_tfidf(job_texts)


# CV text stays in server memory only briefly (never on disk).
@st.cache_data(show_spinner=False, ttl=CV_CACHE_TTL_SECONDS, max_entries=CV_CACHE_MAX_ENTRIES)
def cached_cv_text(pdf_bytes: bytes) -> str:
    return extract_text_from_pdf(pdf_bytes)


@st.cache_data(show_spinner=False)
def cached_market_demand(df: pd.DataFrame) -> pd.DataFrame:
    return skill_demand(df, get_all_skills(df))


# ==============================
# HEADER, DATA, SIDEBAR
# ==============================

inject_css()
hero()

try:
    df_jobs = cached_jobs()
except DatasetError as error:
    st.error(f"The job dataset could not be loaded: {error}")
    st.stop()

tfidf_vectorizer, tfidf_jobs = cached_tfidf(tuple(df_jobs["job_desc_final"]))
all_job_skills = get_all_skills(df_jobs)
market_df = cached_market_demand(df_jobs)


def safe_file_name(name: str, max_length: int = 60) -> str:
    """Display a user-supplied file name as inline code (no Markdown/HTML rendering)."""
    cleaned = "".join(ch for ch in name if ch.isprintable()).replace("`", "'")
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 1] + "…"
    return f"`{cleaned}`"


def filter_options(column: str) -> list[str]:
    return [ALL] + sorted(df_jobs[column].dropna().astype(str).unique().tolist())


with st.sidebar:
    st.header("Job filters")
    selected_type = st.selectbox("Job Type", filter_options("type"))
    selected_experience = st.selectbox("Experience", filter_options("experience"))
    selected_qualification = st.selectbox("Qualification", filter_options("qualification"))

    st.header("Ranking")
    ranking_mode = st.radio(
        "Ranking method",
        [HYBRID_MODE, TEXT_MODE],
        help=(
            f"Hybrid = {MATCH_WEIGHTS['text']:.0%} text similarity + "
            f"{MATCH_WEIGHTS['skills']:.0%} skill coverage + "
            f"{MATCH_WEIGHTS['level']:.0%} seniority fit. "
            "Text only = TF-IDF cosine similarity of the job description."
        ),
    )
    level_choice = st.selectbox("Your level", [AUTO_LEVEL, *LEVELS])

    st.divider()
    st.caption(
        f"Dataset: {len(df_jobs)} AI job offers · {len(all_job_skills)} technical skills. "
        "Your CV is processed in memory and never stored."
    )

# ==============================
# CV UPLOAD
# ==============================

st.subheader("Upload your CV")
uploaded_file = st.file_uploader(
    "Choose your CV (PDF format)",
    type=["pdf"],
    help=f"Text-based PDF, up to {MAX_CV_SIZE_MB} MB and 10 pages.",
)

extracted_cv_text = ""
if uploaded_file is not None:
    try:
        extracted_cv_text = cached_cv_text(uploaded_file.getvalue())
    except CVParsingError as error:
        st.error(str(error))
    else:
        st.success(
            f"CV analysed: {safe_file_name(uploaded_file.name)} "
            f"({uploaded_file.size / 1024:.0f} KB)."
        )

cv_ready = bool(extracted_cv_text.strip())

# ==============================
# EMPTY STATE (no CV yet)
# ==============================

if not cv_ready:
    info_cards([
        ("STEP 1", "Upload your CV", "A text-based PDF. Nothing is stored on the server."),
        ("STEP 2", "See your matches", "Jobs ranked by text similarity, skill coverage and seniority fit — with the reasons."),
        ("STEP 3", "Close the gap", "A learning roadmap of the skills your best matches ask for."),
    ])
    st.write("")
    st.subheader("Job market at a glance")
    overview = st.columns(4)
    overview[0].metric("Job offers", len(df_jobs))
    overview[1].metric("Distinct skills", len(all_job_skills))
    overview[2].metric("Roles", df_jobs["role"].nunique())
    overview[3].metric("Levels", ", ".join(sorted(df_jobs["type"].unique())))
    st.markdown("**Most requested technical skills**")
    st.plotly_chart(demand_chart(market_df, max_skills=10), width="stretch",
                    config={"displayModeBar": False})
    st.stop()

# ==============================
# ANALYSIS (computation only)
# ==============================

cv_tokens, cv_tokens_clean, cv_text_final = preprocess_text(extracted_cv_text)
cv_skills = extract_cv_skills(extracted_cv_text, all_job_skills)

level_estimate = estimate_level(extracted_cv_text)
candidate_level = level_estimate.level if level_choice == AUTO_LEVEL else level_choice

ranked_jobs = hybrid_rank(
    rank_jobs(cv_text_final, tfidf_vectorizer, tfidf_jobs, df_jobs),
    cv_skills,
    candidate_level,
)
if ranking_mode == TEXT_MODE:
    ranked_jobs = ranked_jobs.sort_values("Similarity Score", ascending=False, kind="stable")
score_column = "Match Score" if ranking_mode == HYBRID_MODE else "Similarity Score"

results_df, fallback_used = filter_jobs(
    ranked_jobs, selected_type, selected_experience, selected_qualification
)
top_jobs = results_df.head(TOP_N_JOBS).copy()
top_jobs["Matching Percentage"] = (top_jobs[score_column] * 100).round(2)

best_job = results_df.iloc[0]
best_gap = job_skill_gap(best_job, cv_skills)
global_gap = compute_skill_gap(sorted(all_job_skills), cv_skills)

market_demand = dict(zip(market_df["Skill"], market_df["Demand (%)"]))
profile = build_candidate_profile(extracted_cv_text, cv_skills, market_demand)

recommendations_df = skill_demand(df_jobs, global_gap.missing)
top_recommendations = recommendations_df.head(TOP_N_RECOMMENDATIONS)
roadmap_df = build_learning_roadmap(results_df.head(ROADMAP_MATCHED_JOBS), cv_skills, df_jobs)

# ==============================
# KPI ROW
# ==============================

st.write("")
kpis = st.columns(5)
kpis[0].metric("Best match", f"{best_job[score_column] * 100:.1f}%",
               help="Match score of the #1 job (see the Matches tab for its breakdown).")
kpis[1].metric("Skill coverage", f"{best_gap.coverage:.0f}%",
               help=f"{len(best_gap.matched)} of the {len(best_gap.required)} skills required by the #1 job.")
kpis[2].metric("Skills detected", len(cv_skills))
kpis[3].metric("Your level", candidate_level or "Unknown",
               help=(level_estimate.reason if level_choice == AUTO_LEVEL else "Set manually in the sidebar."))
kpis[4].metric("Jobs analysed", len(results_df) if not fallback_used else len(df_jobs),
               help="Job offers matching the sidebar filters.")

if fallback_used:
    st.warning(
        "No jobs match the selected filters. "
        "Showing all job offers instead."
    )

tab_matches, tab_profile, tab_roadmap, tab_market, tab_report = st.tabs(
    ["Matches", "Profile & skill gap", "Learning roadmap", "Market insights", "Report & export"]
)

# ==============================
# TAB 1 - MATCHES
# ==============================

with tab_matches:
    st.subheader("Top 10 matching jobs")
    if ranking_mode == HYBRID_MODE:
        st.caption(
            f"Match score = {MATCH_WEIGHTS['text']:.0%} × text similarity (relative to your best job) + "
            f"{MATCH_WEIGHTS['skills']:.0%} × skill coverage + {MATCH_WEIGHTS['level']:.0%} × seniority fit. "
            "It ranks jobs for you; it is not a probability of being hired."
        )
        st.plotly_chart(match_breakdown_chart(top_jobs, MATCH_WEIGHTS), width="stretch",
                        config={"displayModeBar": False})
    else:
        st.caption("Ranked by TF-IDF cosine similarity between your CV and each job description.")
        st.plotly_chart(similarity_chart(top_jobs), width="stretch", config={"displayModeBar": False})

    st.dataframe(
        top_jobs[["id", "role", "type", "experience", "qualification",
                  "Matching Percentage", "Similarity Score", "Text Score",
                  "Skill Coverage", "Level Fit"]],
        width="stretch",
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("ID", format="%d"),
            "role": "Role", "type": "Type", "experience": "Experience (yrs)",
            "qualification": "Qualification",
            "Matching Percentage": st.column_config.ProgressColumn(
                "Match (%)", min_value=0, max_value=100, format="%.1f"),
            "Similarity Score": st.column_config.NumberColumn("TF-IDF similarity", format="%.3f"),
            "Text Score": st.column_config.NumberColumn("Text", format="%.2f"),
            "Skill Coverage": st.column_config.NumberColumn("Skills", format="percent"),
            "Level Fit": st.column_config.NumberColumn("Level fit", format="%.1f"),
        },
    )

    st.divider()
    st.subheader("Job details")
    job_names = {row["id"]: f"#{row['id']} · {row['role']} · {row['type']}" for _, row in top_jobs.iterrows()}
    selected_job_id = st.selectbox("Select a Job Offer", list(job_names), format_func=job_names.get)
    selected_job = top_jobs[top_jobs["id"] == selected_job_id].iloc[0]
    selected_gap = job_skill_gap(selected_job, cv_skills)

    st.markdown(f"### {selected_job['role']}")
    facts = st.columns(4)
    facts[0].metric("Match", f"{selected_job['Matching Percentage']:.1f}%")
    facts[1].metric("Text similarity", f"{selected_job['Text Score']:.2f}",
                    help="TF-IDF similarity relative to your best-matching job (1.00 = best).")
    facts[2].metric("Skill coverage (job)", f"{selected_gap.coverage:.0f}%",
                    help=f"{len(selected_gap.matched)} of {len(selected_gap.required)} required skills.")
    facts[3].metric("Level fit", f"{selected_job['Level Fit']:.1f}",
                    help="1.0 same level, 0.5 adjacent level, 0.0 two levels apart.")
    st.caption(
        f"{selected_job['type']} · {selected_job['experience']} years of experience · "
        f"{selected_job['qualification']}"
    )
    have_col, missing_col = st.columns(2)
    with have_col:
        st.markdown("**Skills you have**")
        skill_chips(selected_gap.matched, "have")
    with missing_col:
        st.markdown("**Skills to acquire**")
        skill_chips(selected_gap.missing, "missing")

    with st.expander("Full job description"):
        st.write(selected_job["job_desc"])
        st.markdown(f"**Technical skills:** {selected_job['tech_skills']}")
        st.markdown(f"**Soft skills:** {selected_job['soft_skills']}")

    st.divider()
    st.subheader("Compare jobs")
    compare_ids = st.multiselect(
        "Select up to 3 jobs to compare",
        top_jobs["id"].tolist(),
        default=top_jobs["id"].tolist()[:3],
        max_selections=3,
        format_func=job_names.get,
    )
    if len(compare_ids) >= 2:
        compared = top_jobs.set_index("id").loc[compare_ids].reset_index()
        comparison_summary, comparison_skills = compare_jobs(compared, cv_skills)
        st.dataframe(comparison_summary, width="stretch")
        st.dataframe(comparison_skills, width="stretch")
    else:
        st.caption("Select at least two jobs to see a comparison.")

# ==============================
# TAB 2 - PROFILE & SKILL GAP
# ==============================

with tab_profile:
    st.subheader("Candidate profile")
    st.info(profile.summary)
    if level_choice == AUTO_LEVEL:
        if candidate_level:
            st.write(f"Detected level: **{candidate_level}** ({level_estimate.reason}).")
        else:
            st.write(
                "Level could not be detected "
                f"({level_estimate.reason}); seniority is not used in the ranking. "
                "You can set it in the sidebar."
            )
    else:
        st.write(f"Level set manually: **{candidate_level}**.")
    st.write("**Education detected:**", ", ".join(profile.education) or "not detected")

    st.markdown(f"**Skills detected in your CV** ({len(cv_skills)})")
    if profile.skills_by_category:
        category_cols = st.columns(min(3, len(profile.skills_by_category)))
        for i, (category, skills) in enumerate(profile.skills_by_category.items()):
            with category_cols[i % len(category_cols)]:
                st.markdown(f"*{category}* ({len(skills)})")
                skill_chips(skills)
    else:
        st.caption("No technical skill from the job dataset was found in your CV.")
    if profile.market_strengths:
        st.markdown("**Your most in-demand skills** (share of job offers requiring them)")
        st.write(" · ".join(f"{skill} {pct:.0f}%" for skill, pct in profile.market_strengths))

    st.divider()
    st.subheader("Skill gap: best matching job")
    st.caption(f"Job #{best_job['id']} · {best_job['role']} · {best_job['type']}")
    meter(best_gap.coverage / 100,
          f"Skill coverage {best_gap.coverage:.0f}% — {len(best_gap.matched)} of {len(best_gap.required)} required skills")
    have_col, missing_col = st.columns(2)
    with have_col:
        st.markdown(f"**Matched skills** ({len(best_gap.matched)})")
        skill_chips(best_gap.matched, "have")
    with missing_col:
        st.markdown(f"**Missing skills** ({len(best_gap.missing)})")
        skill_chips(best_gap.missing, "missing")

    st.divider()
    st.subheader("Skill gap: whole job market")
    st.caption(f"All {len(global_gap.required)} distinct skills required across the {len(df_jobs)} job offers.")
    meter(global_gap.coverage / 100,
          f"You have {len(global_gap.matched)} of {len(global_gap.required)} skills "
          f"({global_gap.coverage:.0f}%); {len(global_gap.missing)} are missing")
    have_col, missing_col = st.columns(2)
    with have_col:
        st.markdown(f"**Matched skills** ({len(global_gap.matched)})")
        skill_chips(global_gap.matched, "have")
    with missing_col:
        st.markdown(f"**Missing skills** ({len(global_gap.missing)})")
        skill_chips(global_gap.missing, "missing")

# ==============================
# TAB 3 - LEARNING ROADMAP
# ==============================

with tab_roadmap:
    st.subheader("Learning roadmap")
    st.caption(
        f"Skills missing from your {ROADMAP_MATCHED_JOBS} best-matching jobs, ordered "
        "Foundation → Intermediate → Advanced, then by how many of those jobs need them. "
        "Stages are indicative; links go to official project websites."
    )
    if roadmap_df.empty:
        st.success("You already have every skill required by your best-matching jobs.")
    else:
        stage_cols = st.columns(3)
        for column, stage in zip(stage_cols, ("Foundation", "Intermediate", "Advanced")):
            stage_skills = roadmap_df.loc[roadmap_df["Stage"] == stage, "Skill"].tolist()
            with column:
                st.markdown(f"**{stage}** ({len(stage_skills)})")
                skill_chips(stage_skills)
        st.dataframe(
            roadmap_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Official site": st.column_config.LinkColumn("Official site"),
                "Market demand (%)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.download_button(
            label="Download learning roadmap (CSV)",
            data=roadmap_df.to_csv(index=False),
            file_name="learning_roadmap.csv",
            mime="text/csv",
            on_click="ignore",
        )

# ==============================
# TAB 4 - MARKET INSIGHTS
# ==============================

with tab_market:
    st.subheader("Top 5 skills to improve")
    st.caption("Skills you are missing that the most job offers ask for.")
    top_cols = st.columns(max(1, len(top_recommendations)))
    for column, (rank, (_, row)) in zip(top_cols, enumerate(top_recommendations.iterrows(), start=1)):
        with column:
            st.metric(f"{rank}. {row['Skill']}", f"{row['Demand (%)']:.0f}%",
                      help=f"Required by {row['Demand (%)']:.1f}% of job offers · priority {row['Priority']}")
            st.caption(f"Priority: {row['Priority']}")

    st.divider()
    st.subheader("Demand for your missing skills")
    if recommendations_df.empty:
        st.success("You have every skill found in the job dataset.")
    else:
        priority_counts = (
            recommendations_df["Priority"].value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
        )
        counts = st.columns(3)
        for column, (priority, count) in zip(counts, priority_counts.items()):
            column.metric(f"{priority} priority", int(count),
                          help={"High": "required by ≥ 30% of offers",
                                "Medium": "required by 15–30% of offers",
                                "Low": "required by < 15% of offers"}[priority])
        st.plotly_chart(demand_chart(recommendations_df), width="stretch",
                        config={"displayModeBar": False})
        st.dataframe(recommendations_df.round(2), width="stretch", hide_index=True)

# ==============================
# TAB 5 - REPORT & EXPORT
# ==============================

with tab_report:
    st.subheader("Download your analysis")
    report_col, csv_col = st.columns(2)
    with report_col:
        st.markdown("**PDF report**")
        st.caption("Profile, top 10 matches with score breakdown, skill gap, recommendations and roadmap.")
        # Built only when the button is clicked (deferred callable).
        st.download_button(
            label="Download PDF Report",
            data=partial(
                generate_pdf_report,
                total_jobs=len(df_jobs),
                cv_skills=cv_skills,
                best_job=best_job,
                skill_gap=best_gap,
                top_jobs=top_jobs,
                top_recommendations=top_recommendations,
                score_column=score_column,
                profile=profile,
                roadmap=roadmap_df,
            ),
            file_name="SkillMatch_AI_Report.pdf",
            mime="application/pdf",
            on_click="ignore",
            type="primary",
            width="stretch",
        )
    with csv_col:
        st.markdown("**Skill recommendations (CSV)**")
        st.caption("All missing skills with market demand and priority.")
        # Nothing is written on the server: the file is generated for download only.
        st.download_button(
            label="Download Recommendations CSV",
            data=recommendations_df.to_csv(index=False),
            file_name="skill_recommendations.csv",
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )

# ==============================
# TECHNICAL DETAILS
# ==============================

with st.expander("Technical details"):
    details = st.columns(4)
    details[0].metric("Job offers", len(df_jobs))
    details[1].metric("TF-IDF features", tfidf_jobs.shape[1])
    details[2].metric("CV tokens (raw)", len(cv_tokens))
    details[3].metric("CV tokens (cleaned)", len(cv_tokens_clean))
    st.caption(
        "Pipeline: PDF text extraction (PyMuPDF) → contact details removed → lowercase, "
        "punctuation and stop words removed, lemmatization → TF-IDF (1–2 grams) → cosine "
        "similarity, combined with skill coverage and seniority fit."
    )
    st.text_area("Extracted CV text", extracted_cv_text, height=250)
