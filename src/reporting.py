"""PDF report generation for a CV analysis."""

from html import escape
from io import BytesIO

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.recommendation import SkillGap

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
) -> bytes:
    """Build the analysis report and return the PDF bytes.

    ``score_column`` is the [0, 1] score shown as "Matching (%)"
    ("Match Score" for the hybrid ranking, "Similarity Score" for TF-IDF only).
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

    story = [
        Paragraph("SkillMatch AI", title_style),
        Paragraph("Intelligent Job &amp; Skills Matching Report", body),
        Spacer(1, 20),

        Paragraph("1. CV Analysis Summary", heading_style),
        table([
            ["Metric", "Result"],
            ["Total Job Offers", str(total_jobs)],
            ["Detected Skills", str(len(cv_skills))],
            ["Best Match", f"{best_job[score_column] * 100:.2f}%"],
            ["Skill Coverage", f"{skill_gap.coverage:.2f}%"],
        ], [8 * cm, 8 * cm]),

        Paragraph("2. Best Matching Job", heading_style),
    ]
    for label, column in (("Role", "role"), ("Job Type", "type"),
                          ("Experience", "experience"), ("Qualification", "qualification")):
        story.append(Paragraph(f"<b>{label}:</b> {escape(str(best_job[column]))}", body))
    story.append(Spacer(1, 10))

    story.append(Paragraph("3. Top 10 Matching Jobs", heading_style))
    job_rows = [["ID", "Role", "Type", "Matching (%)"]]
    for _, row in top_jobs.iterrows():
        job_rows.append([
            str(row["id"]),
            Paragraph(escape(str(row["role"])), body),
            Paragraph(escape(str(row["type"])), body),
            f"{row[score_column] * 100:.2f}%",
        ])
    story.append(table(job_rows, [1.5 * cm, 6 * cm, 4 * cm, 3.5 * cm], repeat_header=True))

    story.append(Paragraph("4. Matched Skills", heading_style))
    story.append(Paragraph(escape(", ".join(skill_gap.matched) or "None"), body))
    story.append(Paragraph("5. Missing Skills", heading_style))
    story.append(Paragraph(escape(", ".join(skill_gap.missing) or "None"), body))

    story.append(Paragraph("6. Top 5 Recommended Skills", heading_style))
    rec_rows = [["Skill", "Demand (%)", "Priority"]]
    for _, row in top_recommendations.iterrows():
        rec_rows.append([
            str(row["Skill"]),  # plain table cell: no markup parsing
            f"{row['Demand (%)']:.2f}%",
            str(row["Priority"]),
        ])
    story.append(table(rec_rows, [7 * cm, 5 * cm, 3 * cm]))

    document.build(story)
    return buffer.getvalue()
