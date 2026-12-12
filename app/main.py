"""SkillMatch AI - Streamlit user interface.

Business logic lives in the ``src`` package; this file only handles layout,
caching and user interaction.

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

from src.config import (  # noqa: E402
    LEVELS,
    MATCH_WEIGHTS,
    ROADMAP_MATCHED_JOBS,
    TOP_N_JOBS,
    TOP_N_RECOMMENDATIONS,
)
from src.cv_parser import CVParsingError, extract_text_from_pdf  # noqa: E402
from src.data_loader import DatasetError, get_all_skills, load_jobs  # noqa: E402
from src.matching import ALL, build_tfidf, filter_jobs, hybrid_rank, rank_jobs  # noqa: E402
from src.preprocessing import preprocess_text  # noqa: E402
from src.comparison import compare_jobs  # noqa: E402
from src.profile import build_candidate_profile, estimate_level  # noqa: E402
from src.roadmap import build_learning_roadmap  # noqa: E402
from src.recommendation import compute_skill_gap, job_skill_gap, skill_demand  # noqa: E402
from src.reporting import generate_pdf_report  # noqa: E402
from src.skill_extraction import extract_cv_skills  # noqa: E402

# ==============================
# CONFIGURATION & CACHED RESOURCES
# ==============================

st.set_page_config(
    page_title="SkillMatch AI",
    page_icon="🎯",
    layout="wide"
)


@st.cache_data(show_spinner=False)
def cached_jobs() -> pd.DataFrame:
    return load_jobs()


@st.cache_resource(show_spinner=False)
def cached_tfidf(job_texts: tuple[str, ...]):
    return build_tfidf(job_texts)


@st.cache_data(show_spinner=False)
def cached_cv_text(pdf_bytes: bytes) -> str:
    return extract_text_from_pdf(pdf_bytes)


# ==============================
# APPLICATION HEADER
# ==============================

st.markdown("""
<div style="
    background: linear-gradient(135deg, #141E30, #243B55);
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
">
    <h1 style="color: white; margin: 0;">
        🎯 SkillMatch AI
    </h1>
    <p style="color: #D1D5DB; font-size: 18px; margin-bottom: 0;">
        Intelligent Job & Skills Matching System
    </p>
</div>
""", unsafe_allow_html=True)

st.write(
    """
    Welcome to SkillMatch AI!

    This application analyzes your CV,
    matches your skills with job offers,
    identifies missing skills,
    and recommends skills to improve.
    """
)

st.divider()
st.header("🚀 Get Started")
st.info(
    "Upload your CV to discover the job opportunities "
    "that best match your profile."
)

# ==============================
# CV UPLOAD
# ==============================

st.header("📄 Upload Your CV")

uploaded_file = st.file_uploader(
    "Choose your CV (PDF format)",
    type=["pdf"]
)

extracted_cv_text = ""

if uploaded_file is not None:
    st.success("CV uploaded successfully!")
    st.write("File name:", uploaded_file.name)
    st.write("File size:", f"{uploaded_file.size / 1024:.2f} KB")

    try:
        extracted_cv_text = cached_cv_text(uploaded_file.getvalue())
    except CVParsingError as error:
        st.error(str(error))
    else:
        st.success("Text extracted successfully!")
        st.subheader("Extracted CV Text")
        st.text_area("CV Content", extracted_cv_text, height=300)

cv_ready = bool(extracted_cv_text.strip())

# ==============================
# JOB DATASET
# ==============================

try:
    df_jobs = cached_jobs()
except DatasetError as error:
    st.error(f"The job dataset could not be loaded: {error}")
    st.stop()

st.sidebar.title("⚙️ Job Filters")


def filter_options(column: str) -> list[str]:
    return [ALL] + sorted(df_jobs[column].dropna().astype(str).unique().tolist())


selected_type = st.sidebar.selectbox("Job Type", filter_options("type"))
selected_experience = st.sidebar.selectbox("Experience", filter_options("experience"))
selected_qualification = st.sidebar.selectbox("Qualification", filter_options("qualification"))

st.sidebar.title("🧮 Ranking")
HYBRID_MODE = "Hybrid match (recommended)"
TEXT_MODE = "Text similarity only"
ranking_mode = st.sidebar.radio(
    "Ranking method",
    [HYBRID_MODE, TEXT_MODE],
    help=(
        f"Hybrid = {MATCH_WEIGHTS['text']:.0%} text similarity + "
        f"{MATCH_WEIGHTS['skills']:.0%} skill coverage + "
        f"{MATCH_WEIGHTS['level']:.0%} seniority fit. "
        "Text only = TF-IDF cosine similarity of the job description."
    ),
)
AUTO_LEVEL = "Auto-detect from CV"
level_choice = st.sidebar.selectbox("Your level", [AUTO_LEVEL, *LEVELS])

st.divider()
st.header("📊 Job Dataset")
st.success("Job dataset loaded successfully!")
st.write("Number of Job Offers:", len(df_jobs))
st.write("Available Columns:")
st.write(df_jobs.columns.tolist())

# ==============================
# TF-IDF MODEL
# ==============================

tfidf_vectorizer, tfidf_jobs = cached_tfidf(tuple(df_jobs["job_desc_final"]))

st.divider()
st.header("🧠 AI Matching Engine")
st.success("TF-IDF model initialized successfully!")
st.write("TF-IDF Matrix Shape:", tfidf_jobs.shape)

# ==============================
# CV ANALYSIS
# ==============================

if cv_ready:

    # ---------- Preprocessing ----------
    cv_tokens, cv_tokens_lemmatized, cv_text_final = preprocess_text(extracted_cv_text)

    st.divider()
    st.header("📝 CV Preprocessing")
    st.success("CV preprocessing completed successfully!")
    st.write("Number of tokens before cleaning:", len(cv_tokens))
    st.write("Number of tokens after cleaning:", len(cv_tokens_lemmatized))
    st.write("CV Vector Shape:", (1, tfidf_jobs.shape[1]))

    # ---------- Skills & level (used by the hybrid score) ----------
    all_job_skills = get_all_skills(df_jobs)
    cv_skills = extract_cv_skills(extracted_cv_text, all_job_skills)

    level_estimate = estimate_level(extracted_cv_text)
    candidate_level = level_estimate.level if level_choice == AUTO_LEVEL else level_choice

    # ---------- Ranking & filters ----------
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
    if fallback_used:
        st.warning(
            "No jobs match the selected filters. "
            "Showing all job offers instead."
        )

    top_jobs = results_df.head(TOP_N_JOBS).copy()
    top_jobs["Matching Percentage"] = (top_jobs[score_column] * 100).round(2)

    market_demand = dict(zip(
        *skill_demand(df_jobs, all_job_skills)[["Skill", "Demand (%)"]].T.values
    ))
    profile = build_candidate_profile(extracted_cv_text, cv_skills, market_demand)

    st.divider()
    st.header("👤 Candidate Profile")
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

    if profile.skills_by_category:
        st.markdown("**Skills by category**")
        category_cols = st.columns(min(3, len(profile.skills_by_category)))
        for i, (category, skills) in enumerate(profile.skills_by_category.items()):
            with category_cols[i % len(category_cols)]:
                st.markdown(f"*{category}* ({len(skills)})")
                st.write(", ".join(skills))
    if profile.market_strengths:
        st.markdown("**Your most in-demand skills** (share of job offers requiring them)")
        st.write(" · ".join(f"{skill} {pct:.0f}%" for skill, pct in profile.market_strengths))

    st.divider()
    st.header("🏆 Top 10 Matching Jobs")
    st.caption(
        f"Ranking method: {ranking_mode}. "
        f"Match Score = {MATCH_WEIGHTS['text']:.0%} × Text Score + "
        f"{MATCH_WEIGHTS['skills']:.0%} × Skill Coverage + "
        f"{MATCH_WEIGHTS['level']:.0%} × Level Fit."
    )
    st.dataframe(
        top_jobs[["id", "role", "type", "experience", "qualification",
                  "Matching Percentage", "Similarity Score", "Text Score",
                  "Skill Coverage", "Level Fit"]],
        width="stretch",
        column_config={
            "Matching Percentage": st.column_config.ProgressColumn(
                "Match (%)", min_value=0, max_value=100, format="%.1f"),
            "Similarity Score": st.column_config.NumberColumn("TF-IDF similarity", format="%.3f"),
            "Text Score": st.column_config.NumberColumn(format="%.2f"),
            "Skill Coverage": st.column_config.NumberColumn(format="percent"),
            "Level Fit": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    # ---------- Job details ----------
    st.subheader("🔎 Explore Job Details")

    selected_job_id = st.selectbox("Select a Job Offer", top_jobs["id"].tolist())
    selected_job = top_jobs[top_jobs["id"] == selected_job_id].iloc[0]
    selected_gap = job_skill_gap(selected_job, cv_skills)

    st.markdown(f"### {selected_job['role']}")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Job Type:**", selected_job["type"])
        st.write("**Experience:**", selected_job["experience"])
    with col2:
        st.write("**Qualification:**", selected_job["qualification"])
        st.write("**Matching:**", f"{selected_job['Matching Percentage']:.2f}%")

    st.markdown("**Why this job matches**")
    factor_cols = st.columns(3)
    factor_cols[0].metric("Text similarity", f"{selected_job['Text Score']:.2f}",
                          help="TF-IDF similarity relative to your best-matching job (1.00 = best).")
    factor_cols[1].metric("Skill coverage", f"{selected_gap.coverage:.0f}%",
                          help=f"{len(selected_gap.matched)} of {len(selected_gap.required)} required skills.")
    factor_cols[2].metric("Level fit", f"{selected_job['Level Fit']:.1f}",
                          help="1.0 same level, 0.5 adjacent level, 0.0 two levels apart.")
    st.write("✅ Skills you have:", ", ".join(selected_gap.matched) or "none")
    st.write("❌ Skills to acquire:", ", ".join(selected_gap.missing) or "none")

    st.markdown("**Job Description**")
    st.write(selected_job["job_desc"])
    st.markdown("**Technical Skills**")
    st.write(selected_job["tech_skills"])
    st.markdown("**Soft Skills**")
    st.write(selected_job["soft_skills"])

    # ---------- Job comparison ----------
    st.subheader("⚖️ Compare Jobs")
    compare_ids = st.multiselect(
        "Select up to 3 jobs to compare",
        top_jobs["id"].tolist(),
        default=top_jobs["id"].tolist()[:3],
        max_selections=3,
    )
    if len(compare_ids) >= 2:
        compared = top_jobs.set_index("id").loc[compare_ids].reset_index()
        comparison_summary, comparison_skills = compare_jobs(compared, cv_skills)
        st.dataframe(comparison_summary, width="stretch")
        st.dataframe(comparison_skills, width="stretch")
    else:
        st.caption("Select at least two jobs to see a comparison.")

    # ---------- Matching percentage ----------
    st.subheader("📈 Matching Percentage")
    st.dataframe(
        top_jobs[["id", "role", "type", score_column, "Matching Percentage"]],
        width="stretch"
    )

    st.subheader("📊 Top 10 Job Matching Chart")
    chart_data = pd.DataFrame({
        "Job": top_jobs["id"].astype(str) + " - " + top_jobs["role"].astype(str),
        "Matching Percentage": top_jobs["Matching Percentage"],
    })
    st.bar_chart(
        chart_data,
        x="Job",
        y="Matching Percentage",
        x_label="Job Offers",
        y_label="Matching Percentage (%)",
        sort=False
    )

    # ---------- CV skills extraction ----------
    st.divider()
    st.header("🛠️ CV Skills Extraction")
    st.success("Skills extracted successfully!")
    st.write("Number of detected skills:", len(cv_skills))
    st.write("Detected Technical Skills:")
    st.write(cv_skills)

    # ---------- Skill gap (best job) ----------
    best_job = results_df.iloc[0]
    best_gap = job_skill_gap(best_job, cv_skills)

    st.divider()
    st.header("🎯 Skill Gap Analysis")
    st.subheader("Best Matching Job")
    st.write("Job ID:", best_job["id"])
    st.write("Role:", best_job["role"])
    st.write("Type:", best_job["type"])

    st.subheader("✅ Matched Skills")
    st.write(best_gap.matched)
    st.subheader("❌ Missing Skills")
    st.write(best_gap.missing)
    st.metric("Skill Coverage", f"{best_gap.coverage:.2f}%")

    st.divider()
    st.header("📊 Skill Gap Visualization")
    st.bar_chart(
        pd.DataFrame({
            "Category": ["Matched Skills", "Missing Skills"],
            "Number of Skills": [len(best_gap.matched), len(best_gap.missing)],
        }).set_index("Category"),
        y="Number of Skills",
        y_label="Number of Skills"
    )

    # ---------- Global skill gap ----------
    global_gap = compute_skill_gap(sorted(all_job_skills), cv_skills)

    st.divider()
    st.header("🌍 Global Skill Gap Analysis")
    st.write(f"Analysis based on all {len(df_jobs)} job offers.")

    st.metric("Total Unique Required Skills", len(global_gap.required))
    st.metric("Global Matched Skills", len(global_gap.matched))
    st.metric("Global Missing Skills", len(global_gap.missing))

    st.subheader("✅ Global Matched Skills")
    st.write(global_gap.matched)
    st.subheader("❌ Global Missing Skills")
    st.write(global_gap.missing)

    st.subheader("📊 Global Skill Gap Visualization")
    st.bar_chart(
        pd.DataFrame({
            "Category": ["Matched Skills", "Missing Skills"],
            "Number of Skills": [len(global_gap.matched), len(global_gap.missing)],
        }).set_index("Category"),
        y="Number of Skills",
        y_label="Number of Skills"
    )

    # ---------- Skills demand ----------
    recommendations_df = skill_demand(df_jobs, global_gap.missing)

    st.divider()
    st.header("🎯 Recommended Skills to Learn")
    st.dataframe(recommendations_df.round(2), width="stretch")

    st.subheader("Priority Distribution")
    st.bar_chart(
        recommendations_df["Priority"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )

    # ---------- Top 5 ----------
    top_recommendations = recommendations_df.head(TOP_N_RECOMMENDATIONS)

    st.divider()
    st.header("🏆 Top 5 Skills to Improve")
    for rank, (_, row) in enumerate(top_recommendations.iterrows(), start=1):
        st.write(f"**{rank}. {row['Skill']}**")
        st.write(f"Demand: {row['Demand (%)']:.2f}%")
        st.write(f"Priority: {row['Priority']}")
        st.progress(min(float(row["Demand (%)"]) / 100, 1.0))

    # ---------- Learning roadmap ----------
    roadmap_df = build_learning_roadmap(
        results_df.head(ROADMAP_MATCHED_JOBS), cv_skills, df_jobs
    )

    st.divider()
    st.header("🗺️ Learning Roadmap")
    st.caption(
        f"Skills missing from your {ROADMAP_MATCHED_JOBS} best-matching jobs, ordered "
        "Foundation → Intermediate → Advanced, then by how many of those jobs need them. "
        "Stages are indicative; links go to official project websites."
    )
    if roadmap_df.empty:
        st.success("You already have every skill required by your best-matching jobs.")
    else:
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
            label="📥 Download Learning Roadmap CSV",
            data=roadmap_df.to_csv(index=False),
            file_name="learning_roadmap.csv",
            mime="text/csv",
            on_click="ignore"
        )

    # ---------- Export CSV ----------
    # Nothing is written on the server: the file is generated for download only.
    st.divider()
    st.header("💾 Export Recommendations")
    st.download_button(
        label="📥 Download Recommendations CSV",
        data=recommendations_df.to_csv(index=False),
        file_name="skill_recommendations.csv",
        mime="text/csv",
        on_click="ignore"
    )

    # ---------- PDF report ----------
    # The report is built only when the button is clicked (deferred callable).
    st.divider()
    st.header("📄 Download Analysis Report")
    st.download_button(
        label="📥 Download PDF Report",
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
        width="stretch"
    )

    # ==============================
    # DASHBOARD - KEY PERFORMANCE INDICATORS
    # ==============================

    st.divider()
    st.markdown("""
<h2 style="margin-bottom: 5px;">📊 SkillMatch AI Dashboard</h2>
<p style="color: gray;">Your CV analysis and job market insights</p>
<style>
div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.25);
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Job Offers", len(df_jobs))
    with col2:
        st.metric("Detected Skills", len(cv_skills))
    with col3:
        st.metric("Best Match", f"{best_job[score_column] * 100:.2f}%")
    with col4:
        st.metric("Skill Coverage", f"{best_gap.coverage:.2f}%")
