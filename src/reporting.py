"""PDF report generation for a CV analysis."""

from html import escape
from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.profile import CandidateProfile
from src.recommendation import SkillGap

ROADMAP_ROWS_IN_REPORT = 12

BRAND_COLOR = colors.HexColor("#243B55")

TABLE_STYLE = TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), BRAND_COLOR),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("PADDING", (0, 0), (-1, -1), 6),
])


def generate_pdf_report(
    total_jobs: int,
    cv_skills: list[str],
    best_job: pd.Series,
    skill_gap: SkillGap,
    top_jobs: pd.DataFrame,
    top_recommendations: pd.DataFrame,
    score_column: str = "Similarity Score",
    profile: CandidateProfile | None = None,
    roadmap: pd.DataFrame | None = None,
) -> bytes:
    """Build the analysis report and return the PDF bytes.

    ``score_column`` is the [0, 1] score shown as "Matching (%)"
    ("Match Score" for the hybrid ranking, "Similarity Score" for TF-IDF only).
    ``profile`` and ``roadmap`` add the candidate profile and learning
    roadmap sections when given. When ``top_jobs`` has the hybrid columns
    (Text Score, Skill Coverage, Level Fit) they are shown per job.
    """
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="SkillMatch AI Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle", parent=styles["Title"],
        textColor=BRAND_COLOR, fontSize=22, spaceAfter=15,
    )
    heading_style = ParagraphStyle(
        "CustomHeading", parent=styles["Heading2"],
        textColor=BRAND_COLOR, spaceBefore=12, spaceAfter=8,
    )
    body = styles["BodyText"]

    def table(rows: list[list], col_widths: list[float], repeat_header: bool = False) -> Table:
        t = Table(rows, colWidths=col_widths, repeatRows=1 if repeat_header else 0)
        t.setStyle(TABLE_STYLE)
        return t

    section_number = 0

    def heading(title: str) -> Paragraph:
        nonlocal section_number
        section_number += 1
        return Paragraph(f"{section_number}. {escape(title)}", heading_style)

    story = [
        Paragraph("SkillMatch AI", title_style),
        Paragraph("Intelligent Job &amp; Skills Matching Report", body),
        Spacer(1, 20),
    ]
    if profile is not None:
        story.append(heading("Candidate Profile"))
        story.append(Paragraph(escape(profile.summary), body))
        level = profile.level
        story.append(Paragraph(
            f"<b>Level:</b> {escape(level.level or 'not detected')} ({escape(level.reason)})", body))
        story.append(Paragraph(
            f"<b>Education:</b> {escape(', '.join(profile.education) or 'not detected')}", body))
        for category, skills in profile.skills_by_category.items():
            story.append(Paragraph(f"<b>{escape(category)}:</b> {escape(', '.join(skills))}", body))

    story += [
        heading("CV Analysis Summary"),
        table([
            ["Metric", "Result"],
            ["Total Job Offers", str(total_jobs)],
            ["Detected Skills", str(len(cv_skills))],
            ["Best Match", f"{best_job[score_column] * 100:.2f}%"],
            ["Skill Coverage", f"{skill_gap.coverage:.2f}%"],
        ], [8 * cm, 8 * cm]),

        heading("Best Matching Job"),
    ]
    for label, column in (("Role", "role"), ("Job Type", "type"),
                          ("Experience", "experience"), ("Qualification", "qualification")):
        story.append(Paragraph(f"<b>{label}:</b> {escape(str(best_job[column]))}", body))
    story.append(Spacer(1, 10))

    story.append(heading("Top 10 Matching Jobs"))
    has_breakdown = {"Text Score", "Skill Coverage", "Level Fit"} <= set(top_jobs.columns)
    if has_breakdown:
        job_rows = [["ID", "Role", "Type", "Match (%)", "Text", "Skills", "Level"]]
        widths = [1.3 * cm, 4.6 * cm, 2.6 * cm, 2.3 * cm, 1.8 * cm, 2 * cm, 1.8 * cm]
    else:
        job_rows = [["ID", "Role", "Type", "Matching (%)"]]
        widths = [1.5 * cm, 6 * cm, 4 * cm, 3.5 * cm]
    for _, row in top_jobs.iterrows():
        cells = [
            str(row["id"]),
            Paragraph(escape(str(row["role"])), body),
            Paragraph(escape(str(row["type"])), body),
            f"{row[score_column] * 100:.2f}%",
        ]
        if has_breakdown:
            cells += [f"{row['Text Score']:.2f}", f"{row['Skill Coverage'] * 100:.0f}%",
                      f"{row['Level Fit']:.1f}"]
        job_rows.append(cells)
    story.append(table(job_rows, widths, repeat_header=True))
    if has_breakdown:
        story.append(Paragraph(
            "Match = weighted sum of text similarity (relative to the best job), "
            "skill coverage and seniority fit.", body))

    story.append(heading("Matched Skills"))
    story.append(Paragraph(escape(", ".join(skill_gap.matched) or "None"), body))
    story.append(heading("Missing Skills"))
    story.append(Paragraph(escape(", ".join(skill_gap.missing) or "None"), body))

    story.append(heading("Top 5 Recommended Skills"))
    rec_rows = [["Skill", "Demand (%)", "Priority"]]
    for _, row in top_recommendations.iterrows():
        rec_rows.append([
            str(row["Skill"]),  # plain table cell: no markup parsing
            f"{row['Demand (%)']:.2f}%",
            str(row["Priority"]),
        ])
    story.append(table(rec_rows, [7 * cm, 5 * cm, 3 * cm]))

    if roadmap is not None and not roadmap.empty:
        story.append(heading("Learning Roadmap"))
        story.append(Paragraph(
            "Skills missing from the best-matching jobs, ordered by stage (indicative) "
            "and by how many of those jobs need them.", body))
        road_rows = [["Stage", "Skill", "Needed by", "Market (%)"]]
        for _, row in roadmap.head(ROADMAP_ROWS_IN_REPORT).iterrows():
            road_rows.append([
                str(row["Stage"]), str(row["Skill"]), str(row["Needed by"]),
                f"{row['Market demand (%)']:.1f}",
            ])
        story.append(table(road_rows, [3.2 * cm, 5 * cm, 5 * cm, 3 * cm], repeat_header=True))
        if len(roadmap) > ROADMAP_ROWS_IN_REPORT:
            story.append(Paragraph(
                f"… and {len(roadmap) - ROADMAP_ROWS_IN_REPORT} more skills (see the CSV export).", body))

    document.build(story)
    return buffer.getvalue()
