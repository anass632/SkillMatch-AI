
from io import BytesIO
from html import escape
import fitz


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
    PageBreak
)
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="SkillMatch AI",
    page_icon="🎯",
    layout="wide"
)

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
# Introduction
st.write(
    """
    Welcome to SkillMatch AI!

    This application analyzes your CV,
    matches your skills with job offers,
    identifies missing skills,
    and recommends skills to improve.
    """
)

# Separator
st.divider()

# First section
st.header("🚀 Get Started")

st.info(
    "Upload your CV to discover the job opportunities "
    "that best match your profile."
)
# CV Upload Section
st.header("📄 Upload Your CV")

uploaded_file = st.file_uploader(
    "Choose your CV (PDF format)",
    type=["pdf"]
)

if uploaded_file is not None:
    st.success("CV uploaded successfully!")

    st.write("File name:", uploaded_file.name)
    st.write("File size:", f"{uploaded_file.size / 1024:.2f} KB")

    # Extract text from uploaded PDF
    pdf_document = fitz.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    extracted_cv_text = ""

    for page in pdf_document:
        extracted_cv_text += page.get_text("text")

    pdf_document.close()

    if extracted_cv_text.strip():
        st.success("Text extracted successfully!")

        st.subheader("Extracted CV Text")

        st.text_area(
            "CV Content",
            extracted_cv_text,
            height=300
        )

    else:
        st.warning(
            "No text found in this PDF. "
            "It may be a scanned document."
        )
import pandas as pd
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "processed" / "job_descriptions_clean.csv"


# Load job dataset
df_jobs = pd.read_csv(DATA_PATH)

# ==============================
# SIDEBAR - JOB FILTERS
# ==============================

st.sidebar.title("⚙️ Job Filters")

job_types = ["All"] + sorted(
    df_jobs["type"].dropna().astype(str).unique().tolist()
)

selected_type = st.sidebar.selectbox(
    "Job Type",
    job_types
)

experiences = ["All"] + sorted(
    df_jobs["experience"].dropna().astype(str).unique().tolist()
)

selected_experience = st.sidebar.selectbox(
    "Experience",
    experiences
)

qualifications = ["All"] + sorted(
    df_jobs["qualification"].dropna().astype(str).unique().tolist()
)

selected_qualification = st.sidebar.selectbox(
    "Qualification",
    qualifications
)

st.divider()

st.header("📊 Job Dataset")

st.success("Job dataset loaded successfully!")

st.write("Number of Job Offers:", len(df_jobs))

st.write("Available Columns:")

st.write(df_jobs.columns.tolist())
from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2)
)

# Convert job descriptions into TF-IDF vectors
tfidf_jobs = tfidf_vectorizer.fit_transform(
    df_jobs['job_desc_final'].fillna('')
)

st.divider()

st.header("🧠 AI Matching Engine")

st.success("TF-IDF model initialized successfully!")

st.write("TF-IDF Matrix Shape:", tfidf_jobs.shape)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import WordNetLemmatizer
import string

# Process uploaded CV
if uploaded_file is not None and extracted_cv_text.strip():

    # 1. Convert text to lowercase
    cv_text_lower = extracted_cv_text.lower()

    # 2. Tokenization
    cv_tokens = cv_text_lower.split()

    # 3. Remove stop words
    stop_words = set(ENGLISH_STOP_WORDS)

    cv_tokens_clean = [
        word for word in cv_tokens
        if word not in stop_words
    ]

    # 4. Remove punctuation
    punctuation_to_strip = string.punctuation.replace("+", "").replace("#", "")

    cv_tokens_clean = [
        word.strip(punctuation_to_strip)
        for word in cv_tokens_clean
        if word.strip(punctuation_to_strip)
    ]

    # 5. Lemmatization
    lemmatizer = WordNetLemmatizer()

    cv_tokens_lemmatized = [
        lemmatizer.lemmatize(word)
        for word in cv_tokens_clean
    ]

    # 6. Reconstruct processed text
    cv_text_final = " ".join(cv_tokens_lemmatized)

    # 7. Convert CV into TF-IDF vector
    cv_vector = tfidf_vectorizer.transform([cv_text_final])

    st.divider()
    st.header("📝 CV Preprocessing")

    st.success("CV preprocessing completed successfully!")

    st.write("Number of tokens before cleaning:", len(cv_tokens))
    st.write("Number of tokens after cleaning:", len(cv_tokens_lemmatized))
    st.write("CV Vector Shape:", cv_vector.shape)
from sklearn.metrics.pairwise import cosine_similarity

# Calculate similarity and display top 10 jobs
if uploaded_file is not None and extracted_cv_text.strip():

  # Calculate similarity
  similarity_scores = cosine_similarity(
        cv_vector,
        tfidf_jobs
    ).flatten()

  results_df = df_jobs.copy()

  results_df['Similarity Score'] = similarity_scores

  # Sort jobs by similarity
  results_df = results_df.sort_values(
    by='Similarity Score',
    ascending=False
  )

  # Keep a copy of all results
  all_results_df = results_df.copy()

  # Filter by Job Type
  if selected_type != "All":
    results_df = results_df[
        results_df['type'].astype(str) == selected_type
    ]

  # Filter by Experience
  if selected_experience != "All":
    results_df = results_df[
        results_df['experience'].astype(str) == selected_experience
    ]

  # Filter by Qualification
  if selected_qualification != "All":
    results_df = results_df[
        results_df['qualification'].astype(str) == selected_qualification
    ]

  # Handle empty results
  if results_df.empty:
    st.warning(
        "No jobs match the selected filters. "
        "Showing all job offers instead."
    )
    results_df = all_results_df


  # Get Top 10 filtered jobs
  top_10_jobs = results_df.head(10).copy()

  st.divider()
  st.header("🏆 Top 10 Matching Jobs")

  st.dataframe(
      top_10_jobs[
          ['id', 'role', 'type', 'experience',
           'qualification', 'Similarity Score']
      ],
      use_container_width=True
  )

    # ==============================
# JOB DETAILS
# ==============================

st.subheader("🔎 Explore Job Details")
if uploaded_file is not None and extracted_cv_text.strip():

    # Similarity calculation
    # Filters
    # Top 10 Jobs

    top_10_jobs = results_df.head(10).copy()

    # ==============================
    # JOB DETAILS
    # ==============================

    st.subheader("🔎 Explore Job Details")

    if not top_10_jobs.empty:

        selected_job_id = st.selectbox(
            "Select a Job Offer",
            top_10_jobs['id'].tolist()
        )

        selected_job = top_10_jobs[
            top_10_jobs['id'] == selected_job_id
        ].iloc[0]

        st.markdown(f"### {selected_job['role']}")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Job Type:**", selected_job['type'])
            st.write("**Experience:**", selected_job['experience'])

        with col2:
            st.write("**Qualification:**", selected_job['qualification'])
            st.write(
                "**Matching:**",
                f"{selected_job['Similarity Score'] * 100:.2f}%"
            )

        st.markdown("**Job Description**")
        st.write(selected_job['job_desc'])

        st.markdown("**Technical Skills**")
        st.write(selected_job['tech_skills'])

        st.markdown("**Soft Skills**")
        st.write(selected_job['soft_skills'])
    # Convert similarity scores into percentages
    top_10_jobs['Matching Percentage'] = (
        top_10_jobs['Similarity Score'] * 100
    ).round(2)

    st.subheader("📈 Matching Percentage")

    st.dataframe(
       top_10_jobs[
         ['id', 'role', 'type',
         'Similarity Score', 'Matching Percentage']
      ],
      use_container_width=True
    )
    # Visualize Top 10 Matching Jobs
    st.subheader("📊 Top 10 Job Matching Chart")

    chart_data = top_10_jobs[
       ['role', 'Matching Percentage']
    ].copy()

    chart_data['Job'] = (
       top_10_jobs['id'].astype(str)
       + " - "
       + chart_data['role']
    )

    st.bar_chart(
      chart_data.set_index('Job')['Matching Percentage'],
      x_label="Job Offers",
      y_label="Matching Percentage (%)"
    )
    # Extract unique skills from job dataset
    all_job_skills = set()

    for skills in df_jobs['tech_skills'].dropna():
      for skill in skills.split(','):
        all_job_skills.add(skill.strip())

    # Convert CV text to lowercase
    cv_search_text = extracted_cv_text.lower()

    # Detect skills in CV
    cv_skills = []

    for skill in all_job_skills:
      if skill.lower() in cv_search_text:
        cv_skills.append(skill)

    # Remove duplicates and sort skills
    cv_skills = sorted(set(cv_skills))
    import re

# Define skill aliases
    skill_aliases = {
     'machine learning': 'ML',
     'github': 'GitHub',
     'huggingface': 'Hugging Face',
     'hugging face': 'Hugging Face',
     'prompt engineering': 'Prompt Engineering',
     'langchain': 'LangChain',
     'numpy': 'NumPy',
     'scikit-learn': 'Scikit-learn',
     'apis': 'API'
    }

    # Search for skill aliases in CV
    cv_search_text = extracted_cv_text.lower()

    cv_skills_set = set(cv_skills)

    for alias, canonical_skill in skill_aliases.items():

      skill_pattern = (
        r'(?<![a-z0-9])'
        + re.escape(alias)
        + r'(?![a-z0-9+#])'
      )

      if re.search(skill_pattern, cv_search_text):
        cv_skills_set.add(canonical_skill)

    # Update detected skills
    cv_skills = sorted(cv_skills_set)

    st.subheader("Improved Skill Extraction")

    st.write("Number of detected skills:", len(cv_skills))

    st.write("Improved Detected Skills:", cv_skills)
    

    st.divider()
    st.header("🛠️ CV Skills Extraction")

    st.success("Skills extracted successfully!")

    st.write("Number of detected skills:", len(cv_skills))

    st.write("Detected Technical Skills:")

    st.write(cv_skills)# Select the best matching job
    best_job = results_df.iloc[0]

    # Extract required skills from the job
    required_skills = [
      skill.strip()
      for skill in best_job['tech_skills'].split(',')
      if skill.strip()
    ]

        # Compare improved CV skills with required skills
    cv_skills_set = set(
        skill.lower() for skill in cv_skills
    )

    required_skills_set = set(
        skill.lower() for skill in required_skills
    )

    # Identify matched skills
    matched_skills = [
        skill for skill in required_skills
        if skill.lower() in cv_skills_set
    ]

    # Identify missing skills
    missing_skills = [
        skill for skill in required_skills
        if skill.lower() not in cv_skills_set
    ]

    # Calculate updated skill coverage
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

    st.metric(
      "Skill Coverage",
      f"{skill_coverage:.2f}%"
    )
    # Prepare skill gap data
    skill_gap_data = pd.DataFrame({
      'Category': ['Matched Skills', 'Missing Skills'],
      'Number of Skills': [
        len(matched_skills),
        len(missing_skills)
      ]
    })

    # Display skill gap chart
    st.divider()
    st.header("📊 Skill Gap Visualization")

    st.bar_chart(
      skill_gap_data.set_index('Category'),
      y='Number of Skills',
      y_label="Number of Skills"
    )
    # Collect all technical skills from all job offers
    global_required_skills = set()

    for skills in df_jobs['tech_skills'].dropna():
      for skill in skills.split(','):
        if skill.strip():
            global_required_skills.add(skill.strip())

    # Normalize CV skills
    cv_skills_global = set(
       skill.lower() for skill in cv_skills
    )

    # Identify global matched and missing skills
    global_matched_skills = [
      skill for skill in sorted(global_required_skills)
      if skill.lower() in cv_skills_global
    ]

    global_missing_skills = [
      skill for skill in sorted(global_required_skills)
      if skill.lower() not in cv_skills_global
    ]

    # Display results
    st.divider()
    st.header("🌍 Global Skill Gap Analysis")

    st.write(
    "Analysis based on all 210 job offers."
    )

    st.metric(
     "Total Unique Required Skills",
     len(global_required_skills)
    )

    st.metric(
      "Global Matched Skills",
      len(global_matched_skills)
    )

    st.metric(
      "Global Missing Skills",
      len(global_missing_skills)
    )

    st.subheader("✅ Global Matched Skills")
    st.write(global_matched_skills)

    st.subheader("❌ Global Missing Skills")
    st.write(global_missing_skills)
    # Prepare global skill gap data
    global_skill_gap_df = pd.DataFrame({
      'Category': [
        'Matched Skills',
        'Missing Skills'
       ],
      '  Number of Skills': [
          len(global_matched_skills),
          len(global_missing_skills)
       ]
    })

    # Display global skill gap chart
    st.subheader("📊 Global Skill Gap Visualization")

    st.bar_chart(
      global_skill_gap_df.set_index('Category'),
      
    )
    from collections import Counter

    # Count missing skills in all job offers
    global_missing_counter = Counter()

    for skills in df_jobs['tech_skills'].dropna():

      job_skills = set(
        skill.strip()
        for skill in skills.split(',')
        if skill.strip()
      )

      for skill in job_skills:
        if skill in global_missing_skills:
            global_missing_counter[skill] += 1

    # Calculate demand percentage
    global_skill_demand = {
      skill: (count / len(df_jobs)) * 100
      for skill, count in global_missing_counter.items()
    }

    # Create recommendations DataFrame
    global_recommendations_df = pd.DataFrame({
      'Skill': list(global_skill_demand.keys()),
      'Demand (%)': list(global_skill_demand.values())
    })

    # Sort by demand
    global_recommendations_df = global_recommendations_df.sort_values(
      by='Demand (%)',
      ascending=False
    )

    st.divider()
    st.header("📈 Skills Demand Analysis")

    st.dataframe(
      global_recommendations_df.round(2),
      use_container_width=True)
    # Classify skill priorities
    global_recommendations_df['Priority'] = (
      global_recommendations_df['Demand (%)'].apply(
        lambda x: 'High' if x >= 30
        else 'Medium' if x >= 15
        else 'Low'
      )
    )

    # Display prioritized recommendations
    st.divider()
    st.header("🎯 Recommended Skills to Learn")

    st.dataframe(
      global_recommendations_df.round(2),
      use_container_width=True
    )

    # Display priority statistics
    priority_counts = (
      global_recommendations_df['Priority']
      .value_counts()
    )

    st.subheader("Priority Distribution")
    st.bar_chart(priority_counts)
    # Select the top 5 recommended skills
    top_5_recommendations = global_recommendations_df.head(5)

    st.divider()
    st.header("🏆 Top 5 Skills to Improve")

    for index, row in top_5_recommendations.iterrows():

       st.write(
        f"**{index + 1}. {row['Skill']}**"
      )

       st.write(
        f"Demand: {row['Demand (%)']:.2f}%"
      )

       st.write(
        f"Priority: {row['Priority']}"
      )

       st.progress(
        min(float(row['Demand (%)']) / 100, 1.0)
      )
    # Save recommendations to CSV
    recommendations_path = (
      BASE_DIR / "data" / "processed"
      / "app_skill_recommendations.csv"
    )

    global_recommendations_df.to_csv(
      recommendations_path,
      index=False
    )

    st.divider()
    st.header("💾 Export Recommendations")

    st.success("Recommendations saved successfully!")

    st.write(
      "Saved file:",
      str(recommendations_path)
    )

    # Download recommendations
    csv_data = global_recommendations_df.to_csv(index=False)

    st.download_button(
      label="📥 Download Recommendations CSV",
      data=csv_data,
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

        story = []

        # Report Title
        story.append(Paragraph(
            "SkillMatch AI",
            title_style
        ))

        story.append(Paragraph(
            "Intelligent Job & Skills Matching Report",
            normal_style
        ))

        story.append(Spacer(1, 20))

        # CV Analysis Summary
        story.append(Paragraph(
            "1. CV Analysis Summary",
            heading_style
        ))

        summary_data = [
            ["Metric", "Result"],
            ["Total Job Offers", str(len(df_jobs))],
            ["Detected Skills", str(len(cv_skills))],
            [
                "Best Match",
                f"{best_job['Similarity Score'] * 100:.2f}%"
            ],
            [
                "Skill Coverage",
                f"{skill_coverage:.2f}%"
            ]
        ]

        summary_table = Table(
            summary_data,
            colWidths=[8 * cm, 8 * cm]
        )

        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
            colors.HexColor("#243B55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(summary_table)

        # Best Matching Job
        story.append(Paragraph(
            "2. Best Matching Job",
            heading_style
        ))

        story.append(Paragraph(
            f"<b>Role:</b> {escape(str(best_job['role']))}",
            normal_style
        ))

        story.append(Paragraph(
            f"<b>Job Type:</b> {escape(str(best_job['type']))}",
            normal_style
        ))

        story.append(Paragraph(
            f"<b>Experience:</b> {escape(str(best_job['experience']))}",
            normal_style
        ))

        story.append(Paragraph(
            f"<b>Qualification:</b> {escape(str(best_job['qualification']))}",
            normal_style
        ))

        story.append(Spacer(1, 10))

        # Top 10 Jobs
        story.append(Paragraph(
            "3. Top 10 Matching Jobs",
            heading_style
        ))

        jobs_data = [[
            "ID", "Role", "Type", "Matching (%)"
        ]]

        for _, row in top_10_jobs.iterrows():
            jobs_data.append([
                str(row["id"]),
                Paragraph(escape(str(row["role"])), normal_style),
                Paragraph(escape(str(row["type"])), normal_style),
                f"{row['Similarity Score'] * 100:.2f}%"
            ])

        jobs_table = Table(
            jobs_data,
            colWidths=[1.5*cm, 6*cm, 4*cm, 3.5*cm],
            repeatRows=1
        )

        jobs_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
            colors.HexColor("#243B55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))

        story.append(jobs_table)

        # Matched Skills
        story.append(Paragraph(
            "4. Matched Skills",
            heading_style
        ))

        story.append(Paragraph(
            escape(", ".join(matched_skills) or "None"),
            normal_style
        ))

        # Missing Skills
        story.append(Paragraph(
            "5. Missing Skills",
            heading_style
        ))

        story.append(Paragraph(
            escape(", ".join(missing_skills) or "None"),
            normal_style
        ))

        # Recommendations
        story.append(Paragraph(
            "6. Top 5 Recommended Skills",
            heading_style
        ))

        recommendations_data = [
            ["Skill", "Demand (%)", "Priority"]
        ]

        for _, row in top_5_recommendations.iterrows():
            recommendations_data.append([
                str(row["Skill"]),
                f"{row['Demand (%)']:.2f}%",
                str(row["Priority"])
            ])

        recommendations_table = Table(
            recommendations_data,
            colWidths=[7*cm, 5*cm, 3*cm]
        )

        recommendations_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
            colors.HexColor("#243B55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(recommendations_table)

        # Build PDF
        document.build(story)

        buffer.seek(0)

        return buffer.getvalue()


    # ==========================================
    # DOWNLOAD PDF
    # ==========================================

    st.divider()

    st.header("📄 Download Analysis Report")

    pdf_report = generate_pdf_report()

    st.download_button(
        label="📥 Download PDF Report",
        data=pdf_report,
        file_name="SkillMatch_AI_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )
      
    # ==============================
    # DASHBOARD - KEY PERFORMANCE INDICATORS
    # ==============================

    st.divider()
    st.header("📊 SkillMatch AI Dashboard")
    st.markdown("""
<h2 style="margin-bottom: 5px;">
    📊 Dashboard Overview
</h2>
<p style="color: gray;">
    Your CV analysis and job market insights
</p>
""", unsafe_allow_html=True)

    st.markdown("""
    <style>
     div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.25);
    padding: 18px;
    border-radius: 12px;
   }
   </style>
""" , unsafe_allow_html=True)


    col1, col2, col3, col4 = st.columns(4)

    with col1:
      st.metric("Total Job Offers", len(df_jobs))

    with col2:
      st.metric("Detected Skills", len(cv_skills))

    with col3:
      st.metric(
        "Best Match",
        f"{best_job['Similarity Score'] * 100:.2f}%"
    )

    with col4:
      st.metric(
        "Skill Coverage",
        f"{skill_coverage:.2f}%"
      )