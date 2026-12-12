"""Plotly chart builders for the SkillMatch AI interface.

Colors come from a validated reference palette (dark-mode steps), checked for
>= 3:1 contrast against the app background (#0B1220) and card (#131C31):

- single-series charts use series slot 1 (blue);
- the score breakdown uses slots 1-3 (blue, orange, aqua) in fixed order,
  always with a legend;
- status (have / missing) colors are reserved for skill status and always
  come with an icon and a text label.
"""

import pandas as pd
import plotly.graph_objects as go

# ---- palette (roles, not raw hex, are used below) ----
SURFACE = "#0B1220"
TEXT = "#E2E8F0"
TEXT_MUTED = "#94A3B8"
GRID = "#24304A"
SERIES = ("#338CED", "#E76624", "#00A888")   # categorical slots 1-3 (dark mode)
STATUS_GOOD = "#0AAC23"
STATUS_CRITICAL = "#DC3C3D"

FONT = dict(family="Inter, Segoe UI, Roboto, Helvetica, Arial, sans-serif", color=TEXT, size=13)


def _base_layout(fig: go.Figure, height: int, x_title: str) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=24, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=FONT,
        bargap=0.35,
        hoverlabel=dict(bgcolor="#131C31", bordercolor=GRID, font=dict(color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=TEXT_MUTED)),
    )
    fig.update_xaxes(title=dict(text=x_title, font=dict(color=TEXT_MUTED, size=12)),
                     gridcolor=GRID, gridwidth=1, zeroline=False,
                     linecolor=GRID, tickfont=dict(color=TEXT_MUTED))
    fig.update_yaxes(autorange="reversed", showgrid=False, linecolor=GRID,
                     tickfont=dict(color=TEXT))
    return fig


def job_label(row: pd.Series) -> str:
    return f"#{row['id']} {row['role']} · {row['type']}"


def match_breakdown_chart(top_jobs: pd.DataFrame, weights: dict[str, float]) -> go.Figure:
    """Stacked horizontal bars: weighted contribution of each score component.

    Bar length = Match Score (%), ranked best first. The total is labelled at
    the end of each bar; component values are in the tooltip and the table.
    """
    labels = top_jobs.apply(job_label, axis=1)
    components = (
        ("Text similarity", "Text Score", weights["text"]),
        ("Skill coverage", "Skill Coverage", weights["skills"]),
        ("Seniority fit", "Level Fit", weights["level"]),
    )
    fig = go.Figure()
    for (name, column, weight), color in zip(components, SERIES):
        contribution = top_jobs[column] * weight * 100
        fig.add_bar(
            y=labels, x=contribution, name=name, orientation="h",
            marker=dict(color=color, line=dict(color=SURFACE, width=2)),
            customdata=top_jobs[column],
            hovertemplate=(f"<b>%{{y}}</b><br>{name}: %{{customdata:.2f}} "
                           f"× {weight:.0%} = %{{x:.1f}} pts<extra></extra>"),
        )
    totals = top_jobs["Match Score"] * 100
    fig.add_scatter(
        y=labels, x=totals, mode="text", text=[f"{t:.1f}" for t in totals],
        textposition="middle right", textfont=dict(color=TEXT, size=12),
        showlegend=False, hoverinfo="skip",
    )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 108])
    return _base_layout(fig, height=60 + 34 * len(top_jobs), x_title="Match score (points out of 100)")


def similarity_chart(top_jobs: pd.DataFrame) -> go.Figure:
    """Single-series ranked bars of TF-IDF similarity (text-only ranking mode)."""
    labels = top_jobs.apply(job_label, axis=1)
    values = top_jobs["Similarity Score"] * 100
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker=dict(color=SERIES[0], cornerradius=4),
        text=[f"{v:.1f}" for v in values], textposition="outside",
        textfont=dict(color=TEXT, size=12), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>TF-IDF similarity: %{x:.1f}%<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(values.max() * 1.15, 1)])
    return _base_layout(fig, height=60 + 34 * len(top_jobs), x_title="TF-IDF cosine similarity (%)")


def demand_chart(demand: pd.DataFrame, max_skills: int = 15) -> go.Figure:
    """Single-series ranked bars: share of job offers requiring each skill."""
    data = demand.head(max_skills)
    fig = go.Figure(go.Bar(
        y=data["Skill"], x=data["Demand (%)"], orientation="h",
        marker=dict(color=SERIES[0], cornerradius=4),
        customdata=data["Priority"],
        text=[f"{v:.0f}%" for v in data["Demand (%)"]], textposition="outside",
        textfont=dict(color=TEXT, size=12), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Required by %{x:.1f}% of job offers"
                      "<br>Priority: %{customdata}<extra></extra>",
    ))
    upper = data["Demand (%)"].max() if not data.empty else 1
    fig.update_xaxes(range=[0, upper * 1.15])
    return _base_layout(fig, height=60 + 28 * len(data), x_title="Share of job offers requiring the skill (%)")
