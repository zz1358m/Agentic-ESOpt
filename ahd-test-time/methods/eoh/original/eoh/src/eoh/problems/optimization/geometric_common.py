"""Validation and scoring helpers for the three BES geometry benchmarks.

The public BES benchmark evaluators are the reference for the task contracts.
EoH minimizes objectives, so the concrete problem adapters negate the scores
returned by this module.
"""

from __future__ import annotations

import itertools
import types
from typing import Any, Callable

import numpy as np


SQUARE_CIRCLES = 26
RECTANGLE_CIRCLES = 21
HEILBRONN_POINTS = 13
HEILBRONN_REFERENCE_SCORE = 0.030936889034895654
GEOMETRY_TOLERANCE = 1e-9


def execute_candidate(code: str, function_name: str) -> Any:
    """Execute an EoH candidate and call its zero-argument entry point."""
    module = types.ModuleType("geometric_candidate")
    module.__dict__["np"] = np
    exec(code, module.__dict__)
    candidate = getattr(module, function_name, None)
    if not callable(candidate):
        raise ValueError(f"Candidate must define {function_name}().")
    return candidate()


def _as_finite_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} contains non-finite values.")
    return array


def _validate_nonoverlap(circles: np.ndarray, tolerance: float) -> None:
    radii = circles[:, 2]
    if np.any(radii < 0.0):
        raise ValueError("Circle radii must be non-negative.")

    center_deltas = circles[:, None, :2] - circles[None, :, :2]
    distances = np.sqrt(np.sum(center_deltas * center_deltas, axis=2))
    radius_sums = radii[:, None] + radii[None, :]
    upper = np.triu_indices(circles.shape[0], k=1)
    if np.any(distances[upper] < radius_sums[upper] - tolerance):
        raise ValueError("The returned circles overlap.")


def score_square_packing(output: Any, tolerance: float = GEOMETRY_TOLERANCE) -> float:
    """Validate and score the BES 26-circle unit-square task."""
    if not isinstance(output, (tuple, list)) or len(output) != 2:
        raise ValueError("construct_packing() must return (centers, radii).")
    centers = _as_finite_array(output[0], (SQUARE_CIRCLES, 2), "centers")
    radii = _as_finite_array(output[1], (SQUARE_CIRCLES,), "radii")
    circles = np.column_stack((centers, radii))
    _validate_nonoverlap(circles, tolerance)

    lower = centers - radii[:, None]
    upper = centers + radii[:, None]
    if np.any(lower < -tolerance) or np.any(upper > 1.0 + tolerance):
        raise ValueError("Every circle must lie inside the unit square.")
    return float(np.sum(radii))


def score_rectangle_packing(output: Any, tolerance: float = GEOMETRY_TOLERANCE) -> float:
    """Validate and score 21 circles in a variable rectangle of perimeter 4."""
    circles = _as_finite_array(
        output, (RECTANGLE_CIRCLES, 3), "circles"
    )
    _validate_nonoverlap(circles, tolerance)

    min_x = float(np.min(circles[:, 0] - circles[:, 2]))
    max_x = float(np.max(circles[:, 0] + circles[:, 2]))
    min_y = float(np.min(circles[:, 1] - circles[:, 2]))
    max_y = float(np.max(circles[:, 1] + circles[:, 2]))
    width = max_x - min_x
    height = max_y - min_y
    if width + height > 2.0 + tolerance:
        raise ValueError("The minimum bounding rectangle must have perimeter at most 4.")
    return float(np.sum(circles[:, 2]))


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Return the counter-clockwise strict convex hull via monotone chain."""
    ordered = sorted({(float(x), float(y)) for x, y in points})
    if len(ordered) < 3:
        raise ValueError("At least three distinct non-collinear points are required.")

    def cross(origin, a, b) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (
            a[1] - origin[1]
        ) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)

    upper: list[tuple[float, float]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)

    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
    if hull.shape[0] < 3:
        raise ValueError("The point set has a degenerate convex hull.")
    return hull


def polygon_area(vertices: np.ndarray) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ab = b - a
    ac = c - a
    return 0.5 * abs(float(ab[0] * ac[1] - ab[1] * ac[0]))


def score_heilbronn_convex(output: Any) -> float:
    """Score min triangle area normalized by the 13-point convex-hull area."""
    points = _as_finite_array(output, (HEILBRONN_POINTS, 2), "points")
    hull_area = polygon_area(convex_hull(points))
    if not np.isfinite(hull_area) or hull_area <= 0.0:
        raise ValueError("The point set must have a positive finite convex-hull area.")

    minimum_area = min(
        triangle_area(points[i], points[j], points[k])
        for i, j, k in itertools.combinations(range(HEILBRONN_POINTS), 3)
    )
    score = float(minimum_area / hull_area)
    if not np.isfinite(score):
        raise ValueError("The normalized Heilbronn score is not finite.")
    return score


def score_heilbronn_reference_ratio(output: Any) -> float:
    """Return the BES harness metric: raw normalized area / reference score."""
    return score_heilbronn_convex(output) / HEILBRONN_REFERENCE_SCORE


def evaluate_code(
    code: str,
    function_name: str,
    scorer: Callable[[Any], float],
) -> float | None:
    """Return EoH's minimization objective, or ``None`` for an invalid program."""
    try:
        score = scorer(execute_candidate(code, function_name))
        if not np.isfinite(score):
            return None
        return -float(score)
    except Exception:
        return None
