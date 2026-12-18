# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The camera feed shared between a running sim and the viewer window (src/common/camera_feed.py).

numpy only, so it runs on any interpreter:  python3 -m pytest src/common/tests/test_camera_feed.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import camera_feed as cf  # noqa: E402


def depth_image(value=1.0, h=6, w=10):
    return np.full((h, w), value, dtype=np.float32)


def rgb_image(value=7, h=6, w=10):
    return np.full((h, w, 3), value, dtype=np.uint8)


class WriterTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = self.dir.name

    def writer(self, **kw):
        kw.setdefault("num_envs", 4)
        kw.setdefault("backend", "raycast")
        kw.setdefault("near", 0.28)
        kw.setdefault("far", 2.0)
        return cf.FeedWriter(self.path, **kw)

    def test_meta_is_written_on_creation(self):
        self.writer(num_envs=8, backend="rtx")
        meta = cf.read_meta(self.path)
        self.assertEqual(meta["num_envs"], 8)
        self.assertEqual(meta["backend"], "rtx")
        self.assertEqual((meta["near"], meta["far"]), (0.28, 2.0))
        self.assertFalse(meta["has_rgb"])

    def test_frame_round_trips(self):
        w = self.writer(hz=0)
        self.assertTrue(w.publish(lambda env: (depth_image(1.5), rgb_image(9)), step=3, time_s=0.5))
        frame = cf.read_frame(self.path)
        self.assertEqual(frame["env"], 0)
        self.assertEqual(frame["step"], 3)
        depth, rgb = cf.frame_arrays(frame)
        np.testing.assert_allclose(depth, depth_image(1.5))
        np.testing.assert_array_equal(rgb, rgb_image(9))
        self.assertTrue(cf.read_meta(self.path)["has_rgb"])

    def test_missing_rgb_is_none(self):
        w = self.writer(hz=0)
        w.publish(lambda env: (depth_image(), None), step=1, time_s=0.0)
        self.assertIsNone(cf.read_frame(self.path)["rgb"])
        self.assertFalse(cf.read_meta(self.path)["has_rgb"])

    def test_no_frame_before_first_publish(self):
        self.writer()
        self.assertIsNone(cf.read_frame(self.path))

    def test_selection_decides_which_env_is_fetched(self):
        w = self.writer(hz=0)
        asked = []

        def fetch(env):
            asked.append(env)
            return depth_image(float(env)), None

        w.publish(fetch, step=1, time_s=0.0)
        cf.write_selection(self.path, 3)
        w.publish(fetch, step=2, time_s=0.1)
        self.assertEqual(asked, [0, 3])
        frame = cf.read_frame(self.path)
        self.assertEqual(frame["env"], 3)
        np.testing.assert_allclose(cf.frame_arrays(frame)[0], depth_image(3.0))

    def test_initial_env_is_used_until_a_selection_exists(self):
        w = self.writer(hz=0, initial_env=2)
        self.assertEqual(w.selected_env(), 2)

    def test_out_of_range_selection_is_clamped(self):
        w = self.writer(num_envs=4)
        cf.write_selection(self.path, 99)
        self.assertEqual(w.selected_env(), 3)
        cf.write_selection(self.path, -5)
        self.assertEqual(w.selected_env(), 0)

    def test_corrupt_selection_falls_back(self):
        w = self.writer(initial_env=1)
        with open(os.path.join(self.path, "select.json"), "w") as f:
            f.write("{not json")
        self.assertEqual(w.selected_env(), 1)

    def test_rate_limit(self):
        w = self.writer(hz=10)
        fetch = lambda env: (depth_image(), None)  # noqa: E731
        self.assertTrue(w.publish(fetch, step=1, time_s=0.00))
        self.assertFalse(w.publish(fetch, step=2, time_s=0.05))
        self.assertTrue(w.publish(fetch, step=3, time_s=0.10))

    def test_initial_env_out_of_range_is_rejected(self):
        with self.assertRaises(ValueError):
            self.writer(num_envs=4, initial_env=4)

    def test_reader_never_sees_a_partial_frame(self):
        w = self.writer(hz=0)
        stop = threading.Event()
        bad = []

        def read():
            while not stop.is_set():
                try:
                    frame = cf.read_frame(self.path)
                except Exception as e:  # a torn file would raise here
                    bad.append(e)
                    return
                if frame is not None and len(set(frame["depth"])) != 1:
                    bad.append("mixed frame")
                    return

        t = threading.Thread(target=read)
        t.start()
        for i in range(200):
            w.publish(lambda env, i=i: (depth_image(float(i), 60, 106), None), step=i, time_s=float(i))
        stop.set()
        t.join()
        self.assertEqual(bad, [])

    def test_meta_is_valid_json(self):
        self.writer()
        with open(os.path.join(self.path, "meta.json")) as f:
            self.assertIn("num_envs", json.load(f))


def colorize(depth, near=0.28, far=2.0):
    """colorize_depth on a numpy image, back as (H, W, 3) uint8 (the function itself takes and returns plain data)."""
    d = np.asarray(depth, dtype=np.float32)
    out = cf.colorize_depth(d.ravel().tolist(), near, far)
    return np.frombuffer(out, dtype=np.uint8).reshape(*d.shape, 3)


def gray(depth, near=0.28, far=2.0):
    d = np.asarray(depth, dtype=np.float32)
    out = cf.grayscale_depth(d.ravel().tolist(), near, far)
    return np.frombuffer(out, dtype=np.uint8).reshape(*d.shape, 3)


class GrayscaleTests(unittest.TestCase):
    def test_size_and_type(self):
        out = cf.grayscale_depth([1.0] * 60, 0.28, 2.0)
        self.assertIsInstance(out, bytes)
        self.assertEqual(len(out), 180)

    def test_near_is_white_far_is_black_in_between_is_gray(self):
        out = gray([[0.28, 1.14, 2.0]])
        self.assertEqual(tuple(out[0, 0]), (255, 255, 255))
        self.assertEqual(tuple(out[0, 2]), (0, 0, 0))
        self.assertTrue(120 <= int(out[0, 1, 0]) <= 135)

    def test_the_three_channels_are_equal(self):
        out = gray([[0.5, 0.9, 1.7]])
        np.testing.assert_array_equal(out[..., 0], out[..., 1])
        np.testing.assert_array_equal(out[..., 0], out[..., 2])

    def test_closer_is_brighter(self):
        out = gray([[0.3, 0.6, 1.0, 1.5, 1.95]])[0, :, 0].astype(int)
        self.assertTrue(all(a > b for a, b in zip(out, out[1:])))

    def test_invalid_is_black(self):
        d = [[0.0, float("nan"), float("inf"), -1.0, 0.1, 5.0]]
        np.testing.assert_array_equal(gray(d), np.zeros((1, 6, 3), dtype=np.uint8))

    def test_a_step_of_a_few_centimetres_changes_the_gray_level(self):
        a, b = gray([[1.00, 1.05]])[0, :, 0].astype(int)
        self.assertGreaterEqual(a - b, 5)

    def test_rejects_an_empty_range(self):
        with self.assertRaises(ValueError):
            cf.grayscale_depth([1.0], 2.0, 2.0)


class ColorizeTests(unittest.TestCase):
    def test_shape_and_size(self):
        out = cf.colorize_depth([1.0] * 60, 0.28, 2.0)
        self.assertIsInstance(out, bytes)
        self.assertEqual(len(out), 180)

    def test_invalid_is_black(self):
        d = [[0.0, float("nan"), float("inf"), -1.0, 0.1, 5.0]]
        np.testing.assert_array_equal(colorize(d), np.zeros((1, 6, 3), dtype=np.uint8))

    def test_near_and_far_differ_and_are_not_black(self):
        out = colorize([[0.3, 1.9]])
        self.assertFalse(np.array_equal(out[0, 0], out[0, 1]))
        self.assertGreater(int(out[0, 0].sum()), 0)
        self.assertGreater(int(out[0, 1].sum()), 0)

    def test_matches_realsense_viewer_jet_at_its_control_points(self):
        """RealSense Viewer's Jet runs blue, cyan, yellow, red, dark red; the same colour must mean the same distance."""
        near, far = 0.0, 4.0
        pts = {0.0: (0, 0, 255), 1.0: (0, 255, 255), 2.0: (255, 255, 0), 3.0: (255, 0, 0), 4.0: (50, 0, 0)}
        for z, rgb in pts.items():
            # the exact end of the range is inside it; 0.0 is invalid, so nudge the near end
            zz = max(z, 1e-4)
            got = tuple(int(v) for v in colorize([[zz]], near, far)[0, 0])
            for g, e in zip(got, rgb, strict=True):
                self.assertLessEqual(abs(g - e), 1, f"z={z}: {got} vs {rgb}")

    def test_midpoints_are_linear_between_control_points(self):
        got = colorize([[0.5, 2.5]], 0.0, 4.0).astype(int)
        for g, e in zip(got[0, 0], (0, 128, 255), strict=True):  # blue -> cyan
            self.assertLessEqual(abs(int(g) - e), 1)
        for g, e in zip(got[0, 1], (255, 128, 0), strict=True):  # yellow -> red
            self.assertLessEqual(abs(int(g) - e), 1)

    def test_range_is_fixed_not_per_frame(self):
        """The same depth gets the same colour whatever else is in the frame (RealSense Viewer's fixed preset)."""
        a = colorize([[1.0, 1.5]])[0, 0]
        b = colorize([[1.0, 1.9]])[0, 0]
        np.testing.assert_array_equal(a, b)

    def test_rejects_bad_range(self):
        with self.assertRaises(ValueError):
            cf.colorize_depth([1.0], 2.0, 2.0)


class NoNumpyTests(unittest.TestCase):
    """The viewer runs under the container's system python, which has tkinter but no numpy."""

    def test_feed_module_reads_a_frame_without_numpy(self):
        d = tempfile.mkdtemp()
        w = cf.FeedWriter(d, num_envs=2, backend="rtx", near=0.28, far=2.0, hz=0)
        w.publish(lambda env: (depth_image(1.0), rgb_image(5)), step=1, time_s=0.0)
        code = (
            "import sys; sys.modules['numpy'] = None\n"
            f"sys.path.insert(0, {os.path.dirname(os.path.abspath(cf.__file__))!r})\n"
            "import camera_feed as cf\n"
            f"f = cf.read_frame({d!r}); m = cf.read_meta({d!r})\n"
            "assert f['shape'] == (6, 10) and len(f['depth']) == 60 and len(f['rgb']) == 180, f\n"
            "assert len(cf.colorize_depth(f['depth'], m['near'], m['far'])) == 180\n"
            "cf.write_selection(" + repr(d) + ", 1)\n"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
