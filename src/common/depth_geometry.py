# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry on depth images. NumPy only, so the same code serves the Isaac tests and calibration on the robot.

Camera frame as in the sensor files: x forward (the optical axis), y left, z up. Depth is measured along x.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class FloorFitError(ValueError):
    """No floor plane could be found in the image."""


@dataclass(frozen=True)
class FloorFit:
    height: float  # camera origin above the floor, m
    pitch_deg: float  # positive = tilted down
    roll_deg: float  # positive = left side up
    inlier_fraction: float  # of the valid pixels


def points_from_depth(depth: np.ndarray, k: np.ndarray) -> np.ndarray:
    """(N, 3) points in the camera frame for every finite, positive pixel of a z-depth image in metres."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ok = np.isfinite(depth) & (depth > 0)
    z = depth[ok]
    return np.stack([z, -(u[ok] - k[0, 2]) / k[0, 0] * z, -(v[ok] - k[1, 2]) / k[1, 1] * z], axis=-1)


def fit_floor(
    depth: np.ndarray, k: np.ndarray, *, tolerance: float = 0.015, min_inliers: float = 0.3, trials: int = 300
) -> FloorFit:
    """Fit the dominant plane in ``depth`` and read the camera's pose over it.

    Args:
        depth: z-depth image in metres; zero, negative or non-finite pixels are ignored.
        k: 3x3 intrinsic matrix for this image size.
        tolerance: distance in metres within which a point counts as lying on the plane.
        min_inliers: fraction of the valid pixels that must lie on the plane.
        trials: RANSAC iterations. The random draws are seeded, so the result is repeatable.

    Raises:
        FloorFitError: too few valid pixels, or no plane holds ``min_inliers`` of them.
    """
    points = points_from_depth(depth, k)
    if len(points) < 100:
        raise FloorFitError(f"only {len(points)} valid depth pixels; need at least 100")
    rng = np.random.default_rng(0)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(trials):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        inliers = np.abs((points - a) @ (normal / length)) < tolerance
        if inliers.sum() > best.sum():
            best = inliers
    fraction = best.sum() / len(points)
    if fraction < min_inliers:
        raise FloorFitError(f"no plane found: the best one holds {fraction:.0%} of the pixels, need {min_inliers:.0%}")

    for _ in range(3):  # least squares on the inliers, then re-select them against the refined plane
        centre = points[best].mean(axis=0)
        normal = np.linalg.svd(points[best] - centre, full_matrices=False)[2][-1]
        best = np.abs((points - centre) @ normal) < tolerance
    if normal @ centre > 0:  # point the normal from the floor towards the camera, i.e. up
        normal = -normal
    return FloorFit(
        height=float(-(normal @ centre)),
        pitch_deg=math.degrees(math.asin(float(np.clip(-normal[0], -1.0, 1.0)))),
        roll_deg=math.degrees(math.atan2(float(normal[1]), float(normal[2]))),
        inlier_fraction=float(best.sum() / len(points)),
    )
