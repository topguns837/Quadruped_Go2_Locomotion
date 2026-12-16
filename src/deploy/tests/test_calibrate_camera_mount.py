# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""calibrate_camera_mount.py: saved depth frames of a flat floor -> the mount block for a sensor file."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SRC, "common", "tests"))
from test_depth_geometry import floor_image  # noqa: E402

TOOL = os.path.join(SRC, "deploy", "tools", "calibrate_camera_mount.py")


class CalibrateTool(unittest.TestCase):
    def run_tool(self, frames, *args):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frames.npy")
            np.save(path, frames)
            return subprocess.run([sys.executable, "-B", TOOL, path, *args], capture_output=True, text=True, timeout=120)

    def test_prints_the_mount_block(self):
        frames = np.stack([floor_image(0.46, 27.0, roll_deg=1.5)] * 5)
        done = self.run_tool(frames, "--base_height", "0.337", "--x", "0.30", "--y", "0.02")
        self.assertEqual(done.returncode, 0, done.stderr)
        mount = yaml.safe_load(done.stdout)["mount"]
        self.assertEqual((mount["x"], mount["y"], mount["yaw_deg"]), (0.30, 0.02, 0.0))
        self.assertAlmostEqual(mount["z"], 0.123, delta=0.002)
        self.assertAlmostEqual(mount["pitch_deg"], 27.0, delta=0.1)
        self.assertAlmostEqual(mount["roll_deg"], 1.5, delta=0.1)

    def test_one_bad_frame_does_not_move_the_answer(self):
        frames = np.stack([floor_image(0.46, 27.0)] * 6 + [floor_image(0.60, 10.0)])
        done = self.run_tool(frames, "--base_height", "0.337", "--x", "0.30", "--y", "0.02")
        self.assertAlmostEqual(yaml.safe_load(done.stdout)["mount"]["pitch_deg"], 27.0, delta=0.1)

    def test_a_single_2d_frame_is_accepted(self):
        done = self.run_tool(floor_image(0.46, 23.0), "--base_height", "0.337", "--x", "0.29", "--y", "0.0175")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_no_usable_frames(self):
        done = self.run_tool(np.zeros((3, 60, 106)), "--base_height", "0.337", "--x", "0.29", "--y", "0.0175")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("no frame", done.stderr)

    def test_base_height_is_required(self):
        done = self.run_tool(floor_image(0.46, 23.0), "--x", "0.29", "--y", "0.0175")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--base_height", done.stderr)


if __name__ == "__main__":
    unittest.main()
