# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""mdp/camera_math.py: the mount angles of a sensor file -> the camera's rotation in the base frame.

Pure Python:  python3 -m pytest src/env/tests/test_camera_math.py
"""

import importlib.util
import math
import os
import unittest

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quadruped_go2_locomotion", "mdp", "camera_math.py")
_spec = importlib.util.spec_from_file_location("camera_math", _PATH)
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def rotate(q, v):
    """v rotated by the unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return tuple(sum(a * b for a, b in zip(row, v)) for row in rows)


FORWARD, LEFT, UP = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


class MountQuaternion(unittest.TestCase):
    def assert_maps(self, q, vector, expected):
        for got, want in zip(rotate(q, vector), expected):
            self.assertAlmostEqual(got, want, places=9)

    def test_no_angles_is_the_identity(self):
        self.assertEqual(cm.mount_quat(0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    def test_it_is_a_unit_quaternion(self):
        self.assertAlmostEqual(sum(c * c for c in cm.mount_quat(10.0, 23.0, -5.0)), 1.0, places=12)

    def test_positive_pitch_looks_down(self):
        c, s = math.cos(math.radians(23)), math.sin(math.radians(23))
        q = cm.mount_quat(0.0, 23.0, 0.0)
        self.assert_maps(q, FORWARD, (c, 0.0, -s))
        self.assert_maps(q, UP, (s, 0.0, c))
        self.assert_maps(q, LEFT, LEFT)

    def test_positive_yaw_looks_left(self):
        q = cm.mount_quat(0.0, 0.0, 90.0)
        self.assert_maps(q, FORWARD, LEFT)
        self.assert_maps(q, UP, UP)

    def test_positive_roll_lifts_the_left_side(self):
        q = cm.mount_quat(90.0, 0.0, 0.0)
        self.assert_maps(q, LEFT, UP)
        self.assert_maps(q, FORWARD, FORWARD)

    def test_order_is_yaw_then_pitch_then_roll(self):
        """REP-103: a camera turned left and then tilted still looks down, towards the left."""
        c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
        self.assert_maps(cm.mount_quat(0.0, 30.0, 90.0), FORWARD, (0.0, c, -s))

    def test_roll_does_not_change_where_a_tilted_camera_points(self):
        straight, rolled = cm.mount_quat(0.0, 23.0, 0.0), cm.mount_quat(15.0, 23.0, 0.0)
        self.assert_maps(rolled, FORWARD, rotate(straight, FORWARD))


if __name__ == "__main__":
    unittest.main()
