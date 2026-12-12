"""Small HTML/CSS helpers for a consistent look (theme colors live in
.streamlit/config.toml; chart colors in app/charts.py)."""

from html import escape

import streamlit as st

from app.charts import STATUS_CRITICAL, STATUS_GOOD

CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 1200px; }

.sm-hero {
    background: linear-gradient(120deg, #0F1B33 0%, #13294B 55%, #0E3B43 100%);
    border: 1px solid #1E2A44; border-radius: 16px;
    padding: 28px 32px; margin-bottom: 1.5rem;
}
.sm-hero h1 { color: #F8FAFC; margin: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.01em; }
.sm-hero p  { color: #94A3B8; margin: 6px 0 0 0; font-size: 1.05rem; }
.sm-hero .sm-accent { color: #2DD4BF; }

div[data-testid="stMetric"] {
    background: #131C31; border: 1px solid #1E2A44;
    border-radius: 12px; padding: 14px 18px;
}
div[data-testid="stMetricLabel"] p { color: #94A3B8; font-size: 0.85rem; }

.sm-card {
    background: #131C31; border: 1px solid #1E2A44; border-radius: 12px;
    padding: 16px 18px; height: 100%;
}
.sm-card h4 { margin: 0 0 6px 0; color: #F8FAFC; font-size: 1rem; }
.sm-card p  { margin: 0; color: #94A3B8; font-size: 0.92rem; }
.sm-step { color: #2DD4BF; font-weight: 700; font-size: 0.8rem; letter-spacing: 0.08em; }

.sm-chip {
    display: inline-block; margin: 0 6px 6px 0; padding: 3px 10px;
    border-radius: 999px; font-size: 0.85rem; color: #E2E8F0;
    background: #0F172A; border: 1px solid #334155;
}
.sm-chip .sm-icon { font-weight: 700; margin-right: 4px; }

.sm-meter { background: #1E293B; border-radius: 999px; height: 10px; overflow: hidden; }
.sm-meter > div { height: 100%; border-radius: 999px; background: #2DD4BF; }
.sm-meter-label { color: #94A3B8; font-size: 0.85rem; margin-top: 4px; }

button[data-baseweb="tab"] p { font-size: 0.98rem; font-weight: 600; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero() -> None:
    st.markdown(
        """
        <div class="sm-hero">
          <h1>SkillMatch <span class="sm-accent">AI</span></h1>
          <p>Match your CV to AI job offers, see why each job fits, and get a learning plan for the skills you are missing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_cards(cards: list[tuple[str, str, str]]) -> None:
    """Row of cards: (small label, title, text)."""
    columns = st.columns(len(cards))
    for column, (label, title, text) in zip(columns, cards):
        column.markdown(
            f'<div class="sm-card"><div class="sm-step">{escape(label)}</div>'
            f"<h4>{escape(title)}</h4><p>{escape(text)}</p></div>",
            unsafe_allow_html=True,
        )


def skill_chips(skills: list[str], status: str | None = None) -> None:
    """Skills as chips. status: 'have' / 'missing' adds an icon in the status color
    (the text itself stays in the text color; meaning never relies on color alone)."""
    if not skills:
        st.caption("None")
        return
    icon = ""
    if status == "have":
        icon = f'<span class="sm-icon" style="color:{STATUS_GOOD}">✓</span>'
    elif status == "missing":
        icon = f'<span class="sm-icon" style="color:{STATUS_CRITICAL}">✕</span>'
    chips = "".join(f'<span class="sm-chip">{icon}{escape(skill)}</span>' for skill in skills)
    st.markdown(chips, unsafe_allow_html=True)


def meter(fraction: float, label: str) -> None:
    """Horizontal progress meter (0-1) with a text label underneath."""
    width = max(0.0, min(1.0, fraction)) * 100
    st.markdown(
        f'<div class="sm-meter" role="progressbar" aria-valuenow="{width:.0f}" '
        f'aria-valuemin="0" aria-valuemax="100"><div style="width:{width:.1f}%"></div></div>'
        f'<div class="sm-meter-label">{escape(label)}</div>',
        unsafe_allow_html=True,
    )
