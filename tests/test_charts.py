"""Tests for the Plotly chart builders (structure, values, colors)."""

import unittest

import pandas as pd

import tests.helpers  # noqa: F401
from app.charts import SERIES, demand_chart, match_breakdown_chart, similarity_chart


def top_jobs() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [7, 3], "role": ["AI Engineer", "AI Developer"], "type": ["Junior", "Senior"],
        "Text Score": [1.0, 0.8], "Skill Coverage": [0.5, 1.0], "Level Fit": [1.0, 0.5],
        "Match Score": [0.875, 0.775], "Similarity Score": [0.4, 0.32],
    })


class ChartTests(unittest.TestCase):

    WEIGHTS = {"text": 0.5, "skills": 0.25, "level": 0.25}

    def test_breakdown_segments_sum_to_match_score(self):
        fig = match_breakdown_chart(top_jobs(), self.WEIGHTS)
        bars = [t for t in fig.data if t.type == "bar"]
        self.assertEqual([b.name for b in bars], ["Text similarity", "Skill coverage", "Seniority fit"])
        self.assertEqual([b.marker.color for b in bars], list(SERIES))   # fixed slot order
        totals = [sum(b.x[i] for b in bars) for i in range(2)]
        self.assertAlmostEqual(totals[0], 87.5)
        self.assertAlmostEqual(totals[1], 77.5)
        self.assertEqual(fig.layout.barmode, "stack")

    def test_single_series_charts_use_one_color(self):
        sim = similarity_chart(top_jobs())
        self.assertEqual(len(sim.data), 1)
        self.assertEqual(sim.data[0].marker.color, SERIES[0])
        demand = demand_chart(pd.DataFrame({"Skill": ["A", "B"], "Demand (%)": [40.0, 10.0],
                                            "Priority": ["High", "Low"]}))
        self.assertEqual(demand.data[0].marker.color, SERIES[0])
        self.assertEqual(list(demand.data[0].y), ["A", "B"])

    def test_demand_chart_limits_and_empty(self):
        many = pd.DataFrame({"Skill": [f"S{i}" for i in range(30)], "Demand (%)": range(30, 0, -1),
                             "Priority": ["Low"] * 30})
        self.assertEqual(len(demand_chart(many).data[0].y), 15)
        empty = demand_chart(pd.DataFrame(columns=["Skill", "Demand (%)", "Priority"]))
        self.assertEqual(len(empty.data[0].y), 0)


if __name__ == "__main__":
    unittest.main()
