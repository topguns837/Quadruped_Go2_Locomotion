# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""depth_geometry: recover a camera's height, pitch and roll from a depth image of a flat floor.

The images here are rendered analytically from a known pose.  python3 -m pytest src/common/tests/test_depth_geometry.py
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depth_geometry as dg  # noqa: E402
import sensor_config as sc  # noqa: E402

W, H = 106, 60
K = np.array(sc.intrinsic_matrix(sc.load_sensor("d435_front")["intrinsics"], W, H)).reshape(3, 3)


def floor_image(height, pitch_deg, roll_deg=0.0, max_range=10.0):
    """z-depth of the plane z=0 seen from (0, 0, height); 0 where no ray hits it."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    # rays with unit depth, in the camera frame (x forward, y left, z up)
    rays = np.stack([np.ones_like(u), -(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1]], axis=-1)
    down = (rays @ (ry @ rx).T)[..., 2]
    with np.errstate(divide="ignore"):
        depth = np.where(down < 0, -height / down, 0.0)
    return np.where(depth <= max_range, depth, 0.0)


class FitFloor(unittest.TestCase):
    def assert_pose(self, fit, height, pitch, roll, mm=1.0, deg=0.05):
        self.assertAlmostEqual(fit.height, height, delta=mm / 1000)
        self.assertAlmostEqual(fit.pitch_deg, pitch, delta=deg)
        self.assertAlmostEqual(fit.roll_deg, roll, delta=deg)

    def test_the_planned_pose(self):
        self.assert_pose(dg.fit_floor(floor_image(0.46, 23.0), K), 0.46, 23.0, 0.0)

    def test_other_heights_and_tilts(self):
        for height, pitch in ((0.35, 15.0), (0.50, 30.0), (0.42, 35.0)):
            with self.subTest(height=height, pitch=pitch):
                self.assert_pose(dg.fit_floor(floor_image(height, pitch), K), height, pitch, 0.0)

    def test_roll_and_its_sign(self):
        self.assert_pose(dg.fit_floor(floor_image(0.46, 23.0, roll_deg=4.0), K), 0.46, 23.0, 4.0)
        self.assert_pose(dg.fit_floor(floor_image(0.46, 23.0, roll_deg=-4.0), K), 0.46, 23.0, -4.0)

    def test_sensor_noise(self):
        rng = np.random.default_rng(0)
        image = floor_image(0.46, 23.0, max_range=2.0)
        noisy = np.where(image > 0, image + rng.normal(0, 0.004, image.shape) * image**2, 0.0)
        self.assert_pose(dg.fit_floor(noisy, K), 0.46, 23.0, 0.0, mm=5, deg=0.5)

    def test_an_object_on_the_floor_is_ignored(self):
        image = floor_image(0.46, 23.0)
        image[30:42, 40:60] = 0.55
        self.assert_pose(dg.fit_floor(image, K), 0.46, 23.0, 0.0, mm=5, deg=0.5)

    def test_non_finite_pixels_are_ignored(self):
        image = floor_image(0.46, 23.0)
        image[:5] = np.inf
        image[50:, :10] = np.nan
        self.assert_pose(dg.fit_floor(image, K), 0.46, 23.0, 0.0)

    def test_it_is_deterministic(self):
        image = floor_image(0.46, 23.0)
        image[30:42, 40:60] = 0.55
        self.assertEqual(dg.fit_floor(image, K), dg.fit_floor(image, K))

    def test_an_empty_image_is_refused(self):
        with self.assertRaisesRegex(dg.FloorFitError, "valid"):
            dg.fit_floor(np.zeros((H, W)), K)

    def test_an_image_with_no_plane_is_refused(self):
        rng = np.random.default_rng(0)
        with self.assertRaisesRegex(dg.FloorFitError, "plane"):
            dg.fit_floor(rng.uniform(0.3, 2.0, (H, W)), K)


if __name__ == "__main__":
    unittest.main()
