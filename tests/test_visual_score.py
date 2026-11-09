"""Tests for EASUL's score elements."""

import base64
import re

import pytest


@pytest.fixture(scope="module")
def elements():
    from easul.visual.element.score import (FactorBars, FactorTable,
                                            ScoreLabel, ScoreValue)
    return ScoreValue, ScoreLabel, FactorBars, FactorTable


class TestScoreVisuals:

    RESULT = {
        "value": 2, "label": "MED",
        "ranges": {"LOW": (0, 1), "MED": (2, 2), "HIGH": (3, 5)},
        "matched_factors": [
            {"penalty": 1, "title": "Mental confusion",
             "matched_data": "confusion is true", "expression": "confusion == 1"},
            {"penalty": 1, "title": "Uremia",
             "matched_data": "urea is greater than 19", "expression": "urea > 19"},
        ],
        "data": {"confusion": "1", "urea": "25", "rr": 29, "sbp": "90",
                 "dbp": "66", "age": "78"},
    }

    def _render(self, elements):
        from easul.tests.example import curb65_score_algorithm
        from easul.visual import Visual
        from easul.visual.render import PlainRenderer

        ScoreValue, ScoreLabel, FactorBars, FactorTable = elements

        class Capture(PlainRenderer):
            def render(self, data):
                self.html = data

        visual = Visual(elements=[
            ScoreValue(name="score", title="", round_dp=0),
            ScoreLabel(name="score_lbl", title="", format="[%s]"),
            FactorBars(name="factors", title="Factors", single_block_width=150, height=150),
            FactorTable(name="factor_tab", title="Breakdown"),
        ])
        capture = Capture()
        visual.render(algorithm=curb65_score_algorithm(), result=self.RESULT,
                      renderer=capture)
        return capture.html

    def test_factor_bars_are_drawn_as_an_image(self, elements):
        html = self._render(elements)
        png = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)

        assert png, "no image was drawn"
        assert len(base64.b64decode(png.group(1))) > 1000

    def test_factor_table_lists_each_contribution(self, elements):
        html = self._render(elements)

        assert "Mental confusion" in html
        assert "Uremia" in html
