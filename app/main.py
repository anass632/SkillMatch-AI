import re
import string
from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path

import fitz
import nltk
import pandas as pd
import streamlit as st
from nltk.stem import WordNetLemmatizer
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================
# CONFIGURATION
# ==============================

st.set_page_config(
    page_title="SkillMatch AI",
    page_icon="🎯",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "job_descriptions_clean.csv"

# Skill aliases: text found in the CV -> canonical skill in the dataset
SKILL_ALIASES = {
    'machine learning': 'ML',
    'github': 'GitHub',
    'huggingface': 'Hugging Face',
    'hugging face': 'Hugging Face',
    'prompt engineering': 'Prompt Engineering',
    'langchain': 'LangChain',
    'numpy': 'NumPy',
    'scikit-learn': 'Scikit-learn',
    'apis': 'API',
    'tensorflow': 'TensorFlow/PyTorch',
    'pytorch': 'TensorFlow/PyTorch',
}


def priority_from_demand(demand):
    if demand >= 30:
        return 'High'
    if demand >= 15:
        return 'Medium'
    return 'Low'


def skill_in_text(skill, text):
    """Whole-word search, so that e.g. 'R' or 'C' do not match inside words."""
    pattern = (
        r'(?<![a-z0-9])'
        + re.escape(skill.lower())
        + r'(?![a-z0-9+#])'
    )
    return re.search(pattern, text) is not None


def split_skills(skills):
    return [s.strip() for s in str(skills).split(',') if s.strip()]


@st.cache_resource
def get_lemmatizer():
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
    return WordNetLemmatizer()


@st.cache_data
def load_jobs():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def build_tfidf(job_texts):
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(job_texts)
    return vectorizer, matrix


def preprocess_cv(text):
    """Same pipeline as notebooks/02_cv_matching.ipynb."""
    tokens = text.lower().split()
    tokens_clean = [w for w in tokens if w not in ENGLISH_STOP_WORDS]

    punctuation_to_strip = string.punctuation.replace("+", "").replace("#", "")
    tokens_clean = [
        w.strip(punctuation_to_strip)
        for w in tokens_clean
        if w.strip(punctuation_to_strip)
    ]

    lemmatizer = get_lemmatizer()
    tokens_lemmatized = [lemmatizer.lemmatize(w) for w in tokens_clean]
    return tokens, tokens_lemmatized, " ".join(tokens_lemmatized)


def extract_cv_skills(cv_text, all_skills):
    search_text = ' '.join(cv_text.lower().split())
    found = {skill for skill in all_skills if skill_in_text(skill, search_text)}
    for alias, canonical in SKILL_ALIASES.items():
        if skill_in_text(alias, search_text):
            found.add(canonical)
    return sorted(found)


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
        with fitz.open(stream=uploaded_file.getvalue(), filetype="pdf") as pdf_document:
            for page in pdf_document:
                extracted_cv_text += page.get_text("text")
    except Exception as error:
        st.error(f"Could not read this PDF: {error}")

    if extracted_cv_text.strip():
        st.success("Text extracted successfully!")
        st.subheader("Extracted CV Text")
        st.text_area("CV Content", extracted_cv_text, height=300)
    elif not extracted_cv_text:
        st.warning(
            "No text found in this PDF. "
            "It may be a scanned document."
        )

cv_ready = uploaded_file is not None and bool(extracted_cv_text.strip())

# ==============================
# JOB DATASET
# ==============================

df_jobs = load_jobs()

st.sidebar.title("⚙️ Job Filters")

job_types = ["All"] + sorted(df_jobs["type"].dropna().astype(str).unique().tolist())
selected_type = st.sidebar.selectbox("Job Type", job_types)

experiences = ["All"] + sorted(df_jobs["experience"].dropna().astype(str).unique().tolist())
selected_experience = st.sidebar.selectbox("Experience", experiences)

qualifications = ["All"] + sorted(df_jobs["qualification"].dropna().astype(str).unique().tolist())
selected_qualification = st.sidebar.selectbox("Qualification", qualifications)

st.divider()
st.header("📊 Job Dataset")
st.success("Job dataset loaded successfully!")
st.write("Number of Job Offers:", len(df_jobs))
st.write("Available Columns:")
st.write(df_jobs.columns.tolist())

# ==============================
# TF-IDF MODEL
# ==============================

tfidf_vectorizer, tfidf_jobs = build_tfidf(
    tuple(df_jobs['job_desc_final'].fillna('').astype(str))
)

st.divider()
st.header("🧠 AI Matching Engine")
st.success("TF-IDF model initialized successfully!")
st.write("TF-IDF Matrix Shape:", tfidf_jobs.shape)

# ==============================
# CV ANALYSIS
# ==============================

if cv_ready:

    # ---------- Preprocessing ----------
    cv_tokens, cv_tokens_lemmatized, cv_text_final = preprocess_cv(extracted_cv_text)
    cv_vector = tfidf_vectorizer.transform([cv_text_final])

    st.divider()
    st.header("📝 CV Preprocessing")
    st.success("CV preprocessing completed successfully!")
    st.write("Number of tokens before cleaning:", len(cv_tokens))
    st.write("Number of tokens after cleaning:", len(cv_tokens_lemmatized))
    st.write("CV Vector Shape:", cv_vector.shape)

    # ---------- Similarity ----------
    similarity_scores = cosine_similarity(cv_vector, tfidf_jobs).flatten()

    all_results_df = df_jobs.copy()
    all_results_df['Similarity Score'] = similarity_scores
    all_results_df = all_results_df.sort_values(by='Similarity Score', ascending=False)

    results_df = all_results_df
    if selected_type != "All":
        results_df = results_df[results_df['type'].astype(str) == selected_type]
    if selected_experience != "All":
        results_df = results_df[results_df['experience'].astype(str) == selected_experience]
    if selected_qualification != "All":
        results_df = results_df[results_df['qualification'].astype(str) == selected_qualification]

    if results_df.empty:
        st.warning(
            "No jobs match the selected filters. "
            "Showing all job offers instead."
        )
        results_df = all_results_df

    top_10_jobs = results_df.head(10).copy()
    top_10_jobs['Matching Percentage'] = (top_10_jobs['Similarity Score'] * 100).round(2)

    st.divider()
    st.header("🏆 Top 10 Matching Jobs")
    st.dataframe(
        top_10_jobs[['id', 'role', 'type', 'experience',
                     'qualification', 'Similarity Score']],
        width="stretch"
    )

    # ---------- Job details ----------
    st.subheader("🔎 Explore Job Details")

    selected_job_id = st.selectbox("Select a Job Offer", top_10_jobs['id'].tolist())
    selected_job = top_10_jobs[top_10_jobs['id'] == selected_job_id].iloc[0]

    st.markdown(f"### {selected_job['role']}")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Job Type:**", selected_job['type'])
        st.write("**Experience:**", selected_job['experience'])
    with col2:
        st.write("**Qualification:**", selected_job['qualification'])
        st.write("**Matching:**", f"{selected_job['Similarity Score'] * 100:.2f}%")

    st.markdown("**Job Description**")
    st.write(selected_job['job_desc'])
    st.markdown("**Technical Skills**")
    st.write(selected_job['tech_skills'])
    st.markdown("**Soft Skills**")
    st.write(selected_job['soft_skills'])

    # ---------- Matching percentage ----------
    st.subheader("📈 Matching Percentage")
    st.dataframe(
        top_10_jobs[['id', 'role', 'type', 'Similarity Score', 'Matching Percentage']],
        width="stretch"
    )

    st.subheader("📊 Top 10 Job Matching Chart")
    chart_data = pd.DataFrame({
        'Job': top_10_jobs['id'].astype(str) + " - " + top_10_jobs['role'].astype(str),
        'Matching Percentage': top_10_jobs['Matching Percentage'],
    })
    st.bar_chart(
        chart_data,
        x='Job',
        y='Matching Percentage',
        x_label="Job Offers",
        y_label="Matching Percentage (%)",
        sort=False
    )

    # ---------- CV skills extraction ----------
    all_job_skills = set()
    for skills in df_jobs['tech_skills'].dropna():
        all_job_skills.update(split_skills(skills))

    cv_skills = extract_cv_skills(extracted_cv_text, all_job_skills)

    st.divider()
    st.header("🛠️ CV Skills Extraction")
    st.success("Skills extracted successfully!")
    st.write("Number of detected skills:", len(cv_skills))
    st.write("Detected Technical Skills:")
    st.write(cv_skills)

    # ---------- Skill gap (best job) ----------
    best_job = results_df.iloc[0]
    required_skills = list(dict.fromkeys(split_skills(best_job['tech_skills'])))
    cv_skills_lower = {s.lower() for s in cv_skills}

    matched_skills = [s for s in required_skills if s.lower() in cv_skills_lower]
    missing_skills = [s for s in required_skills if s.lower() not in cv_skills_lower]
    skill_coverage = (
        len(matched_skills) / len(required_skills) * 100
        if required_skills else 0
    )

    st.divider()
    st.header("🎯 Skill Gap Analysis")
    st.subheader("Best Matching Job")
    st.write("Job ID:", best_job['id'])
    st.write("Role:", best_job['role'])
    st.write("Type:", best_job['type'])

    st.subheader("✅ Matched Skills")
    st.write(matched_skills)
    st.subheader("❌ Missing Skills")
    st.write(missing_skills)
    st.metric("Skill Coverage", f"{skill_coverage:.2f}%")

    skill_gap_data = pd.DataFrame({
        'Category': ['Matched Skills', 'Missing Skills'],
        'Number of Skills': [len(matched_skills), len(missing_skills)]
    })

    st.divider()
    st.header("📊 Skill Gap Visualization")
    st.bar_chart(
        skill_gap_data.set_index('Category'),
        y='Number of Skills',
        y_label="Number of Skills"
    )

    # ---------- Global skill gap ----------
    global_required_skills = sorted(all_job_skills)
    global_matched_skills = [s for s in global_required_skills if s.lower() in cv_skills_lower]
    global_missing_skills = [s for s in global_required_skills if s.lower() not in cv_skills_lower]

    st.divider()
    st.header("🌍 Global Skill Gap Analysis")
    st.write(f"Analysis based on all {len(df_jobs)} job offers.")

    st.metric("Total Unique Required Skills", len(global_required_skills))
    st.metric("Global Matched Skills", len(global_matched_skills))
    st.metric("Global Missing Skills", len(global_missing_skills))

    st.subheader("✅ Global Matched Skills")
    st.write(global_matched_skills)
    st.subheader("❌ Global Missing Skills")
    st.write(global_missing_skills)

    global_skill_gap_df = pd.DataFrame({
        'Category': ['Matched Skills', 'Missing Skills'],
        'Number of Skills': [len(global_matched_skills), len(global_missing_skills)]
    })

    st.subheader("📊 Global Skill Gap Visualization")
    st.bar_chart(
        global_skill_gap_df.set_index('Category'),
        y='Number of Skills',
        y_label="Number of Skills"
    )

    # ---------- Skills demand ----------
    global_missing_set = set(global_missing_skills)
    global_missing_counter = Counter()
    for skills in df_jobs['tech_skills'].dropna():
        for skill in set(split_skills(skills)):
            if skill in global_missing_set:
                global_missing_counter[skill] += 1

    global_recommendations_df = pd.DataFrame({
        'Skill': list(global_missing_counter.keys()),
        'Demand (%)': [c / len(df_jobs) * 100 for c in global_missing_counter.values()]
    })
    global_recommendations_df = global_recommendations_df.sort_values(
        by='Demand (%)', ascending=False
    ).reset_index(drop=True)
    global_recommendations_df['Priority'] = (
        global_recommendations_df['Demand (%)'].apply(priority_from_demand)
    )

    st.divider()
    st.header("🎯 Recommended Skills to Learn")
    st.dataframe(global_recommendations_df.round(2), width="stretch")

    st.subheader("Priority Distribution")
    priority_counts = (
        global_recommendations_df['Priority']
        .value_counts()
        .reindex(['High', 'Medium', 'Low'], fill_value=0)
    )
    st.bar_chart(priority_counts)

    # ---------- Top 5 ----------
    top_5_recommendations = global_recommendations_df.head(5)

    st.divider()
    st.header("🏆 Top 5 Skills to Improve")
    for rank, (_, row) in enumerate(top_5_recommendations.iterrows(), start=1):
        st.write(f"**{rank}. {row['Skill']}**")
        st.write(f"Demand: {row['Demand (%)']:.2f}%")
        st.write(f"Priority: {row['Priority']}")
        st.progress(min(float(row['Demand (%)']) / 100, 1.0))

    # ---------- Export CSV ----------
    recommendations_path = BASE_DIR / "data" / "processed" / "app_skill_recommendations.csv"
    global_recommendations_df.to_csv(recommendations_path, index=False)

    st.divider()
    st.header("💾 Export Recommendations")
    st.success("Recommendations saved successfully!")
    st.write("Saved file:", str(recommendations_path))
    st.download_button(
        label="📥 Download Recommendations CSV",
        data=global_recommendations_df.to_csv(index=False),
        file_name="skill_recommendations.csv",
        mime="text/csv"
    )

    # ==========================================
    # PDF REPORT EXPORT
    # ==========================================

    def generate_pdf_report():
        buffer = BytesIO()
        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=1.5 * cm,
            leftMargin=1.5 * cm,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#243B55"),
            fontSize=22,
            spaceAfter=15
        )
        heading_style = ParagraphStyle(
            "CustomHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#243B55"),
            spaceBefore=12,
            spaceAfter=8
        )
        normal_style = styles["BodyText"]
        header_table_style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]

        story = [
            Paragraph("SkillMatch AI", title_style),
            Paragraph("Intelligent Job & Skills Matching Report", normal_style),
            Spacer(1, 20),
            Paragraph("1. CV Analysis Summary", heading_style),
        ]

        summary_table = Table(
            [
                ["Metric", "Result"],
                ["Total Job Offers", str(len(df_jobs))],
                ["Detected Skills", str(len(cv_skills))],
                ["Best Match", f"{best_job['Similarity Score'] * 100:.2f}%"],
                ["Skill Coverage", f"{skill_coverage:.2f}%"],
            ],
            colWidths=[8 * cm, 8 * cm]
        )
        summary_table.setStyle(TableStyle(header_table_style))
        story.append(summary_table)

        story.append(Paragraph("2. Best Matching Job", heading_style))
        for label, column in [("Role", "role"), ("Job Type", "type"),
                              ("Experience", "experience"),
                              ("Qualification", "qualification")]:
            story.append(Paragraph(
                f"<b>{label}:</b> {escape(str(best_job[column]))}",
                normal_style
            ))
        story.append(Spacer(1, 10))

        story.append(Paragraph("3. Top 10 Matching Jobs", heading_style))
        jobs_data = [["ID", "Role", "Type", "Matching (%)"]]
        for _, row in top_10_jobs.iterrows():
            jobs_data.append([
                str(row["id"]),
                Paragraph(escape(str(row["role"])), normal_style),
                Paragraph(escape(str(row["type"])), normal_style),
                f"{row['Similarity Score'] * 100:.2f}%"
            ])
        jobs_table = Table(
            jobs_data,
            colWidths=[1.5 * cm, 6 * cm, 4 * cm, 3.5 * cm],
            repeatRows=1
        )
        jobs_table.setStyle(TableStyle(header_table_style))
        story.append(jobs_table)

        story.append(Paragraph("4. Matched Skills", heading_style))
        story.append(Paragraph(escape(", ".join(matched_skills) or "None"), normal_style))

        story.append(Paragraph("5. Missing Skills", heading_style))
        story.append(Paragraph(escape(", ".join(missing_skills) or "None"), normal_style))

        story.append(Paragraph("6. Top 5 Recommended Skills", heading_style))
        recommendations_data = [["Skill", "Demand (%)", "Priority"]]
        for _, row in top_5_recommendations.iterrows():
            recommendations_data.append([
                str(row["Skill"]),
                f"{row['Demand (%)']:.2f}%",
                str(row["Priority"])
            ])
        recommendations_table = Table(
            recommendations_data,
            colWidths=[7 * cm, 5 * cm, 3 * cm]
        )
        recommendations_table.setStyle(TableStyle(header_table_style))
        story.append(recommendations_table)

        document.build(story)
        return buffer.getvalue()

    st.divider()
    st.header("📄 Download Analysis Report")
    st.download_button(
        label="📥 Download PDF Report",
        data=generate_pdf_report(),
        file_name="SkillMatch_AI_Report.pdf",
        mime="application/pdf",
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
        st.metric("Best Match", f"{best_job['Similarity Score'] * 100:.2f}%")
    with col4:
        st.metric("Skill Coverage", f"{skill_coverage:.2f}%")
