# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""fit_depth_noise.py: clips extracted from realsense-viewer recordings -> the noise: block for src/common/sensors/*.yaml."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SRC, "common"))
sys.path.insert(0, os.path.join(SRC, "common", "tests"))
import depth_math as dm  # noqa: E402
from test_depth_fit import CLEAN, CX, CY, FX, H, W, floor  # noqa: E402

TOOL = os.path.join(SRC, "deploy", "tools", "fit_depth_noise.py")
B = 0.05


def save_clip(path, frames):
    np.savez_compressed(
        path, depth_mm=np.rint(np.asarray(frames) * 1000).astype(np.uint16), t_s=np.arange(len(frames)) / 60.0,
        width=W, height=H, fx=FX, fy=FX, ppx=CX, ppy=CY, baseline_m=B,
    )


def far_scene():
    return np.linspace(1.6, 6.0, W * H).reshape(H, W)


def make(scene, n, seed0=0, **kw):
    return np.stack([dm.apply_sensor_noise(scene, rng=np.random.default_rng(seed0 + i),
                                           **{**CLEAN, "disparity_px": 0.0, "subpixel_steps": 0, **kw}) for i in range(n)])


class FitTool(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([sys.executable, "-B", TOOL, *args], capture_output=True, text=True, timeout=300)

    def test_prints_a_noise_block_from_a_static_wall_and_far_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            wall, far = os.path.join(tmp, "wall.npz"), os.path.join(tmp, "far.npz")
            save_clip(wall, make(np.full((H, W), 1.6), 40, disparity_px=0.1, subpixel_steps=32))
            save_clip(far, make(far_scene(), 1, subpixel_steps=32))
            done = self.run_tool(far, "--static", wall)
            self.assertEqual(done.returncode, 0, done.stderr)
            block = yaml.safe_load(done.stdout.split("---")[-1])["noise"]
            self.assertAlmostEqual(block["disparity_px"], 0.1, delta=0.015)
            self.assertEqual(block["subpixel_steps"], 32)
            self.assertAlmostEqual(block["baseline_m"], B, places=6)

    def test_says_what_it_could_not_fit_and_keeps_the_current_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            far = os.path.join(tmp, "far.npz")
            save_clip(far, make(far_scene(), 1, subpixel_steps=8))
            done = self.run_tool(far)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("disparity_px", done.stdout)
            self.assertIn("not fitted", done.stdout)
            block = yaml.safe_load(done.stdout.split("---")[-1])["noise"]
            self.assertEqual(block["subpixel_steps"], 8)
            self.assertIn("disparity_px", block)  # the shipped value, unchanged

    def test_a_floor_clip_gives_the_noise_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "floor.npz")
            save_clip(fl, np.stack([make(floor(), 1, seed0=i, disparity_px=0.1)[0] for i in range(4)]))
            done = self.run_tool(fl)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("floor", done.stdout.lower())

    def floor_frames(self, n=30, seed0=0, height=0.5, patches=(0.08, 0.2), **over):
        """A floor at the sensor's native size with known single-pixel dropout and (by default) large dead areas, the pose
        wandering like a hand-held clip. Smooth depth error: 6.3 sensor pixels = 1.4 policy pixels."""
        params = {**CLEAN, "near": 0.1, "far": 12.0, "disparity_px": 0.08, "subpixel_steps": 32, "dropout_1m": 0.02,
                  "dropout_exp": 2.4, "noise_corr_px": 6.3, "occlusion_margin_px": 6.0, **over}
        frames = []
        for i in range(n):
            rng = np.random.default_rng(seed0 + i)
            dead = dm.dead_patch_mask(H, W, rng, coverage=patches, n_patches=(1, 2)) if patches else None
            frames.append(dm.apply_sensor_noise(floor(height=height, pitch_deg=10.0 + 10.0 * i / max(n - 1, 1)),
                                                rng=rng, dead_mask=dead, **params))
        return np.stack(frames)

    def test_a_floor_clip_gives_the_hole_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "floor.npz")
            save_clip(fl, self.floor_frames())
            done = self.run_tool("--floor", fl)
            self.assertEqual(done.returncode, 0, done.stderr)
            block = yaml.safe_load(done.stdout.split("---")[-1])["noise"]
            self.assertAlmostEqual(block["dropout_1m"], 0.02, delta=0.008)
            self.assertAlmostEqual(block["dropout_exp"], 2.4, delta=0.6)
            self.assertAlmostEqual(block["occlusion_margin_px"], 6.0 * 106 / W, delta=0.2)
            self.assertAlmostEqual(block["noise_corr_px"], 1.4, delta=0.4)
            for gone in ("blob_w_px", "blob_h_px", "blob_far_w_px", "speckle_dropout", "edge_dropout_rel"):
                self.assertNotIn(gone, block)

    def test_the_report_shows_the_model_against_the_recording_per_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "floor.npz")
            save_clip(fl, self.floor_frames())
            out = self.run_tool("--floor", fl).stdout.split("---")[0]
            self.assertIn("real", out)
            self.assertIn("model", out)
            rows = [ln for ln in out.splitlines() if ln.strip().startswith("z=")]
            self.assertGreaterEqual(len(rows), 4)
            self.assertIn("large dead areas", out.lower())
            self.assertIn("autocorrelation", out.lower())

    def test_dropout_scale_is_a_choice_not_a_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "floor.npz")
            save_clip(fl, self.floor_frames(n=20))
            done = self.run_tool("--floor", fl)
            self.assertRegex(done.stdout, r"dropout_scale: .*not fitted")
            shipped = yaml.safe_load(open(os.path.join(SRC, "common", "sensors", "d435_front.yaml")))["noise"]
            block = yaml.safe_load(done.stdout.split("---")[-1])["noise"]
            self.assertEqual(block["dropout_scale"], shipped["dropout_scale"])

    def test_a_time_window_picks_part_of_a_clip(self):
        """A recording mixes scenes: only the seconds named are used."""
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "mixed.npz")
            dense = self.floor_frames(n=20, dropout_1m=0.15)  # a very different floor first
            usual = self.floor_frames(n=20, seed0=100)
            save_clip(fl, np.concatenate([dense, usual]))  # 60 Hz: the second floor starts at 20/60 s
            done = self.run_tool("--floor", f"{fl}:{20 / 60 + 0.001}:{40 / 60}")
            self.assertEqual(done.returncode, 0, done.stderr)
            block = yaml.safe_load(done.stdout.split("---")[-1])["noise"]
            self.assertAlmostEqual(block["dropout_1m"], 0.02, delta=0.008)

    def test_without_a_floor_clip_the_hole_values_are_kept_and_said_not_to_be_fitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            far = os.path.join(tmp, "far.npz")
            save_clip(far, make(far_scene(), 1, subpixel_steps=8))
            done = self.run_tool(far)
            shipped = yaml.safe_load(open(os.path.join(SRC, "common", "sensors", "d435_front.yaml")))["noise"]
            block = yaml.safe_load(done.stdout.split("---")[-1])["noise"]
            for key in ("dropout_1m", "dropout_exp", "noise_corr_px", "occlusion_margin_px"):
                self.assertEqual(block[key], shipped[key], key)
                self.assertRegex(done.stdout, rf"{key}: not fitted")

    def test_a_floor_clip_with_no_floor_in_it_is_reported_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            junk = os.path.join(tmp, "junk.npz")
            save_clip(junk, np.random.default_rng(0).uniform(0.3, 3.0, (8, H, W)))
            done = self.run_tool("--floor", junk)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertRegex(done.stdout, r"dropout_1m: not fitted.*")

    def test_a_bad_window_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "floor.npz")
            save_clip(fl, self.floor_frames(n=6))
            for bad in (f"{fl}:5", f"{fl}:a:b", f"{fl}:3:1"):
                done = self.run_tool("--floor", bad)
                self.assertNotEqual(done.returncode, 0, bad)
                self.assertIn("--floor", done.stderr)

    def test_a_window_with_no_frames_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            fl = os.path.join(tmp, "floor.npz")
            save_clip(fl, self.floor_frames(n=6))
            done = self.run_tool("--floor", f"{fl}:50:60")
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("no frames", done.stderr)

    def test_a_missing_file_is_an_error(self):
        done = self.run_tool("/nonexistent/clip.npz")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("clip.npz", done.stderr)


if __name__ == "__main__":
    unittest.main()
