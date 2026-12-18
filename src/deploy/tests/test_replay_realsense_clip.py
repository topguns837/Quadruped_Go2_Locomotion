# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""replay_realsense_clip: a real recording played into the camera window exactly as the robot would hand it to the policy.

    python3 -m pytest src/deploy/tests/test_replay_realsense_clip.py
"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(SRC, "common"))
sys.path.insert(0, os.path.join(SRC, "deploy", "tools"))
import camera_feed as cf  # noqa: E402
import depth_math as dm  # noqa: E402
import replay_realsense_clip as rr  # noqa: E402
import sensor_config as sc  # noqa: E402

TOOL = os.path.join(SRC, "deploy", "tools", "replay_realsense_clip.py")
W, H = 480, 270
SENSOR = sc.load_sensor("d435_front")
NEAR, FAR = SENSOR["range"]["near"], SENSOR["range"]["far"]


def clip_frames(n=12):
    rng = np.random.default_rng(0)
    frames = rng.uniform(0.1, 6.0, (n, H, W))
    frames[:, :20, :40] = 0.0  # a hole
    return frames


def save_clip(path, frames, fps=60.0):
    np.savez_compressed(path, depth_mm=np.rint(np.asarray(frames) * 1000).astype(np.uint16),
                        t_s=np.arange(len(frames)) / fps, width=W, height=H, fx=240.12, fy=240.12, ppx=242.7, ppy=136.4,
                        baseline_m=0.05)


class PrepareTests(unittest.TestCase):
    def test_is_what_the_robot_does_to_a_frame(self):
        f = clip_frames(1)[0]
        got = rr.prepare(f, 60, 106, NEAR, FAR)
        want = dm.clip_range(dm.resize_nearest(f, 60, 106), NEAR, FAR)
        np.testing.assert_array_equal(got, want)
        self.assertEqual(got.shape, (60, 106))

    def test_readings_outside_the_range_and_holes_are_no_reading(self):
        f = np.full((H, W), 1.0)
        f[:100] = 5.0
        f[200:] = 0.1
        got = rr.prepare(f, 60, 106, NEAR, FAR)
        self.assertEqual(float(got[0, 0]), 0.0)  # beyond far
        self.assertEqual(float(got[-1, 0]), 0.0)  # nearer than near
        self.assertEqual(float(got[30, 50]), 1.0)

    def test_it_never_invents_a_depth_between_a_hole_and_a_surface(self):
        got = rr.prepare(clip_frames(1)[0], 60, 106, NEAR, FAR)
        self.assertTrue(set(np.unique(got).round(3)).issubset(set(np.unique(np.rint(clip_frames(1)[0] * 1000) / 1000).round(3)) | {0.0}))


class ToolTests(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([sys.executable, "-B", TOOL, *args], capture_output=True, text=True, timeout=120)

    def test_the_last_frame_published_is_the_preprocessed_last_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, out = os.path.join(tmp, "c.npz"), os.path.join(tmp, "feed")
            frames = clip_frames()
            save_clip(clip, frames)
            done = self.run_tool(clip, "--feed_dir", out, "--once", "--speed", "0")
            self.assertEqual(done.returncode, 0, done.stderr)
            frame = cf.read_frame(out)
            depth, _ = cf.frame_arrays(frame)
            want = rr.prepare(np.rint(frames[-1] * 1000) / 1000, 60, 106, NEAR, FAR)
            np.testing.assert_allclose(depth, want, atol=1e-6)
            self.assertEqual(frame["step"], len(frames) - 1)
            meta = cf.read_meta(out)
            self.assertEqual((meta["near"], meta["far"], meta["num_envs"], meta["backend"]), (NEAR, FAR, 1, "real"))

    def test_a_time_window_plays_only_those_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, out = os.path.join(tmp, "c.npz"), os.path.join(tmp, "feed")
            save_clip(clip, clip_frames(30))
            done = self.run_tool(clip, "--feed_dir", out, "--once", "--speed", "0", "--window", "0.1:0.2")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(cf.read_frame(out)["step"], 12)  # t = 0.2 s at 60 Hz

    def test_it_plays_at_the_speed_the_clip_was_recorded_at(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, out = os.path.join(tmp, "c.npz"), os.path.join(tmp, "feed")
            save_clip(clip, clip_frames(30))  # half a second
            import time

            start = time.time()
            self.assertEqual(self.run_tool(clip, "--feed_dir", out, "--once").returncode, 0)
            took = time.time() - start
            self.assertGreater(took, 0.45)
            self.assertLess(took, 6.0)  # interpreter start-up included

    def test_a_missing_clip_or_a_bad_window_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = os.path.join(tmp, "c.npz")
            save_clip(clip, clip_frames(4))
            self.assertNotEqual(self.run_tool(os.path.join(tmp, "nope.npz"), "--once").returncode, 0)
            for bad in ("5", "a:b", "3:1"):
                done = self.run_tool(clip, "--once", "--speed", "0", "--window", bad)
                self.assertNotEqual(done.returncode, 0, bad)
            done = self.run_tool(clip, "--once", "--speed", "0", "--window", "50:60")
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("no frames", done.stderr)

    def test_it_says_where_to_open_the_viewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip, out = os.path.join(tmp, "c.npz"), os.path.join(tmp, "feed")
            save_clip(clip, clip_frames(3))
            done = self.run_tool(clip, "--feed_dir", out, "--once", "--speed", "0")
            self.assertIn("camera_viewer.py", done.stdout)
            self.assertIn(out, done.stdout)


if __name__ == "__main__":
    unittest.main()
