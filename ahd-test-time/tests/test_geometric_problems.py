from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from eoh.problems.optimization.geometric_common import (
    HEILBRONN_REFERENCE_SCORE,
    score_heilbronn_convex,
    score_heilbronn_reference_ratio,
    score_rectangle_packing,
    score_square_packing,
)
from eoh.problems.problems import Probs
from eoh.methods.eoh.eoh_evolution import Evolution


SQUARE_SEED = """
def construct_packing():
    centers = np.array(
        [[(i + 0.5) / 5.0, (j + 0.5) / 5.0] for j in range(5) for i in range(5)]
        + [[0.0, 0.0]], dtype=float)
    radii = np.array([0.1] * 25 + [0.0], dtype=float)
    return centers, radii
"""

RECTANGLE_SEED = """
def circle_packing21():
    radius = 0.1
    return np.array([[radius + 2*radius*i, radius + 2*radius*j, radius]
                     for j in range(3) for i in range(7)], dtype=float)
"""

HEILBRONN_SEED = """
def heilbronn_convex13():
    angles = 2*np.pi*np.arange(13, dtype=float)/13.0
    return np.column_stack((np.cos(angles), np.sin(angles)))
"""


class GeometryScorerTest(unittest.TestCase):
    def test_reference_seed_layouts_are_valid(self):
        centers = np.array(
            [[(i + 0.5) / 5.0, (j + 0.5) / 5.0] for j in range(5) for i in range(5)]
            + [[0.0, 0.0]],
            dtype=float,
        )
        radii = np.array([0.1] * 25 + [0.0], dtype=float)
        self.assertAlmostEqual(score_square_packing((centers, radii)), 2.5)

        rectangle = np.array(
            [[0.1 + 0.2 * i, 0.1 + 0.2 * j, 0.1]
             for j in range(3) for i in range(7)],
            dtype=float,
        )
        self.assertAlmostEqual(score_rectangle_packing(rectangle), 2.1)

        angles = 2.0 * np.pi * np.arange(13) / 13.0
        points = np.column_stack((np.cos(angles), np.sin(angles)))
        raw_score = score_heilbronn_convex(points)
        self.assertGreater(raw_score, 0.0)
        self.assertAlmostEqual(
            score_heilbronn_reference_ratio(points),
            raw_score / HEILBRONN_REFERENCE_SCORE,
        )

    def test_invalid_geometry_is_rejected(self):
        centers = np.full((26, 2), 0.5)
        radii = np.full(26, 0.1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            score_square_packing((centers, radii))

        oversized = np.zeros((21, 3), dtype=float)
        oversized[:, 0] = np.arange(21, dtype=float)
        with self.assertRaisesRegex(ValueError, "perimeter"):
            score_rectangle_packing(oversized)

        collinear = np.column_stack((np.arange(13), np.zeros(13)))
        with self.assertRaisesRegex(ValueError, "hull"):
            score_heilbronn_convex(collinear)


class GeometryAHDAdapterTest(unittest.TestCase):
    def test_problem_registry_and_minimization_objectives(self):
        cases = [
            ("circle_packing_square", SQUARE_SEED, -2.5),
            ("circle_packing_rect", RECTANGLE_SEED, -2.1),
            ("heilbronn_convex", HEILBRONN_SEED, None),
        ]
        for name, code, expected in cases:
            with self.subTest(name=name):
                problem = Probs(SimpleNamespace(problem=name)).get_problem()
                objective = problem.evaluate(code)
                self.assertIsNotNone(objective)
                self.assertTrue(math.isfinite(objective))
                self.assertLess(objective, 0.0)
                if expected is not None:
                    self.assertAlmostEqual(objective, expected)
                seed_objective = problem.evaluate(problem.seed_code)
                self.assertIsNotNone(seed_objective)
                self.assertTrue(math.isfinite(seed_objective))

    def test_invalid_candidate_returns_none(self):
        problem = Probs(SimpleNamespace(problem="circle_packing_square")).get_problem()
        self.assertIsNone(problem.evaluate("def wrong_name():\n    return None"))

    def test_zero_argument_prompts_load(self):
        for name in (
            "circle_packing_square",
            "circle_packing_rect",
            "heilbronn_convex",
        ):
            with self.subTest(name=name):
                problem = Probs(SimpleNamespace(problem=name)).get_problem()
                self.assertEqual(problem.prompts.get_func_inputs(), [])

    def test_evolution_formats_zero_argument_contract(self):
        problem = Probs(SimpleNamespace(problem="circle_packing_square")).get_problem()
        with patch(
            "eoh.methods.eoh.eoh_evolution.InterfaceLLM", return_value=object()
        ):
            evolution = Evolution(
                None,
                None,
                None,
                True,
                "http://unused.invalid/completions",
                False,
                problem.prompts,
            )
        self.assertIn("accept 0 input(s): none", evolution.get_prompt_i1())


if __name__ == "__main__":
    unittest.main()
