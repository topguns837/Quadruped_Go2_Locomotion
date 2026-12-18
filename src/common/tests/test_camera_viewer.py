# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The pure parts of the camera viewer window (src/common/camera_viewer.py). The Tk window itself is not opened here.

    python3 -m pytest src/common/tests/test_camera_viewer.py
"""

import os
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import camera_viewer as cv  # noqa: E402


class PpmTests(unittest.TestCase):
    def test_header_and_payload(self):
        img = bytes(range(2 * 3 * 3))
        ppm = cv.to_ppm(img, 3, 2, scale=1)
        self.assertTrue(ppm.startswith(b"P6\n3 2\n255\n"))
        self.assertEqual(ppm[len(b"P6\n3 2\n255\n"):], img)

    def test_upscale_repeats_pixels(self):
        img = bytearray(2 * 2 * 3)
        img[3:6] = bytes((1, 2, 3))  # row 0, column 1
        ppm = cv.to_ppm(bytes(img), 2, 2, scale=3)
        header = b"P6\n6 6\n255\n"
        self.assertTrue(ppm.startswith(header))
        body = np.frombuffer(ppm[len(header):], dtype=np.uint8).reshape(6, 6, 3)
        np.testing.assert_array_equal(body[0, 3:6], np.tile((1, 2, 3), (3, 1)))
        np.testing.assert_array_equal(body[2, 5], (1, 2, 3))
        np.testing.assert_array_equal(body[0, 0], (0, 0, 0))

    def test_rejects_wrong_size(self):
        with self.assertRaises(ValueError):
            cv.to_ppm(bytes(10), 2, 2)


class LabelTests(unittest.TestCase):
    def test_env_labels(self):
        self.assertEqual(cv.env_labels(3), ["env 0", "env 1", "env 2"])

    def test_env_from_label(self):
        self.assertEqual(cv.env_from_label("env 12"), 12)

    def test_env_from_label_rejects_junk(self):
        with self.assertRaises(ValueError):
            cv.env_from_label("robot")


class StatusTests(unittest.TestCase):
    def test_waiting_when_no_frame(self):
        self.assertIn("waiting", cv.status_text(None, None, now=0.0).lower())

    def test_normal(self):
        meta = {"num_envs": 4, "backend": "rtx", "has_rgb": True}
        frame = {"env": 2, "step": 40, "written_at": 100.0}
        text = cv.status_text(meta, frame, now=100.2)
        self.assertIn("env 2", text)
        self.assertIn("step 40", text)

    def test_stale_frame_is_flagged(self):
        meta = {"num_envs": 4, "backend": "rtx", "has_rgb": True}
        frame = {"env": 0, "step": 1, "written_at": 100.0}
        self.assertIn("stale", cv.status_text(meta, frame, now=110.0).lower())

    def test_rgb_unavailable_is_explained(self):
        meta = {"num_envs": 4, "backend": "raycast", "has_rgb": False}
        self.assertIn("raycast", cv.rgb_placeholder(meta))
        self.assertIn("rtx", cv.rgb_placeholder(meta))

    def test_a_replayed_real_clip_has_no_rgb_and_says_so_without_mentioning_flags(self):
        text = cv.rgb_placeholder({"backend": "real"})
        self.assertIn("replay", text.lower())
        self.assertNotIn("show_rgb", text)
        self.assertNotIn("rtx", text.lower())

    def test_the_depth_colour_range_is_stated(self):
        text = cv.depth_legend({"near": 0.28, "far": 2.0})
        self.assertIn("0.28", text)
        self.assertIn("2.0", text)
        self.assertIn("black", text.lower())
        self.assertEqual(cv.depth_legend(None), "")

    def test_rgb_placeholder_for_rtx_without_rgb_asks_for_flag(self):
        meta = {"num_envs": 4, "backend": "rtx", "has_rgb": False}
        self.assertIn("show_rgb", cv.rgb_placeholder(meta))


class FrameRateTests(unittest.TestCase):
    def test_a_frame_is_new_until_its_step_has_been_drawn(self):
        self.assertTrue(cv.is_new_frame({"env": 0, "step": 5}, None))
        self.assertFalse(cv.is_new_frame({"env": 0, "step": 5}, (0, 5)))
        self.assertTrue(cv.is_new_frame({"env": 0, "step": 6}, (0, 5)))

    def test_switching_robot_is_new_even_on_the_same_step(self):
        self.assertTrue(cv.is_new_frame({"env": 3, "step": 5}, (0, 5)))

    def test_no_frame_is_never_new(self):
        self.assertFalse(cv.is_new_frame(None, None))

    def test_rate_counts_arrivals_in_the_last_second(self):
        times = [10.0 + i * 0.02 for i in range(50)]  # 50 per second
        self.assertAlmostEqual(cv.frame_rate(times, now=10.98), 50.0, delta=1.0)

    def test_rate_ignores_old_arrivals(self):
        self.assertEqual(cv.frame_rate([1.0, 1.1, 1.2], now=10.0), 0.0)

    def test_status_shows_the_rate(self):
        meta = {"num_envs": 4, "backend": "rtx", "has_rgb": True}
        frame = {"env": 0, "step": 1, "written_at": 100.0}
        self.assertIn("48 fps", cv.status_text(meta, frame, now=100.1, fps=48.2))


class NoNumpyTests(unittest.TestCase):
    def test_viewer_imports_without_numpy(self):
        code = (
            "import sys; sys.modules['numpy'] = None\n"
            f"sys.path.insert(0, {os.path.dirname(os.path.abspath(cv.__file__))!r})\n"
            "import camera_viewer\n"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
