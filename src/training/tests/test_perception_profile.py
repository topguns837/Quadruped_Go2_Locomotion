# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The ``perception:`` block of a training profile. A run is blind unless its profile has one.

Pure Python + yaml:  python3 -m pytest src/training/tests/test_perception_profile.py
"""

import contextlib
import glob
import io
import os
import sys
import tempfile
import unittest

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import train_profile as tp  # noqa: E402

VISION_TASK = "Quadruped-Locomotion-Go2-Rough-Vision"


class _Base(unittest.TestCase):
    def path(self, perception=None, phase_overrides=None, **top) -> str:
        raw = {
            "experiment_name": "exp", "run_dir": "run", "num_phases": 2,
            "phases": [{"name": "a", "iterations": 10},
                       {"name": "b", "iterations": 10, "overrides": phase_overrides or {}}],
            **top,
        }
        if perception is not None:
            raw["perception"] = perception
        f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        self.addCleanup(os.unlink, f.name)
        with f:
            yaml.safe_dump(raw, f)
        return f.name

    def load(self, *args, **kwargs):
        return tp.load_profile(self.path(*args, **kwargs))

    def refused(self, message, *args, **kwargs):
        with self.assertRaisesRegex(tp.ProfileError, message):
            self.load(*args, **kwargs)


class BlindIsUnchanged(_Base):
    def test_no_block_means_no_depth_overrides(self):
        profile = self.load()
        self.assertEqual(tp.effective_overrides(profile, 0), {})
        self.assertEqual(profile.task, tp.DEFAULT_TASK)

    def test_every_shipped_profile_without_a_block_emits_no_depth_overrides(self):
        for path in glob.glob(os.path.join(os.path.dirname(HERE), "profiles", "*.yaml")):
            with open(path) as f:
                if "perception" in yaml.safe_load(f):
                    continue
            profile = tp.load_profile(path)
            for i in range(len(profile.phases)):
                keys = [k for k in tp.effective_overrides(profile, i) if k.startswith("env.depth.")]
                self.assertEqual(keys, [], path)

    def test_depth_overrides_without_a_block_are_refused(self):
        self.refused("perception", overrides={"env.depth.mount.pitch_deg": 30.0})

    def test_depth_overrides_in_a_phase_without_a_block_are_refused(self):
        self.refused("perception", phase_overrides={"env.depth.range.far": 3.0})

    def test_vision_task_without_a_block_is_refused(self):
        self.refused("perception", task=VISION_TASK)


class TheBlock(_Base):
    def test_sensor_values_become_hydra_overrides(self):
        ov = tp.effective_overrides(self.load({"sensor": "d435_front"}), 0)
        self.assertEqual(ov["env.depth.sensor"], "d435_front")
        self.assertEqual(ov["env.depth.mount.x"], 0.29)
        self.assertEqual(ov["env.depth.mount.pitch_deg"], 23.0)
        self.assertAlmostEqual(ov["env.depth.intrinsics.fx"], 240.121826, places=5)
        self.assertEqual(ov["env.depth.image.width"], 106)
        self.assertEqual(ov["env.depth.timing.latency_ms"], [40.0, 140.0])

    def test_backend_defaults_to_raycast(self):
        self.assertEqual(tp.effective_overrides(self.load({"sensor": "d435_front"}), 0)["env.depth.backend"], "raycast")

    def test_backend_can_be_rtx(self):
        profile = self.load({"sensor": "d435_front", "backend": "rtx"})
        self.assertEqual(tp.effective_overrides(profile, 0)["env.depth.backend"], "rtx")

    def test_unknown_backend(self):
        self.refused("backend", {"sensor": "d435_front", "backend": "povray"})

    def test_sensor_is_required(self):
        self.refused("sensor", {"backend": "raycast"})

    def test_unknown_sensor(self):
        self.refused("no_such_camera", {"sensor": "no_such_camera"})

    def test_typo_in_the_block(self):
        self.refused("back_end", {"sensor": "d435_front", "back_end": "rtx"})

    def test_block_must_be_a_mapping(self):
        self.refused("mapping", "d435_front")

    def test_task_defaults_to_the_vision_task(self):
        self.assertEqual(self.load({"sensor": "d435_front"}).task, VISION_TASK)

    def test_blind_task_with_a_block_is_refused(self):
        self.refused("Vision", {"sensor": "d435_front"}, task=tp.DEFAULT_TASK)


class Precedence(_Base):
    """code default < sensor file < profile < phase < CLI"""

    def test_profile_beats_the_sensor_file(self):
        profile = self.load({"sensor": "d435_front"}, overrides={"env.depth.mount.pitch_deg": 28.0})
        self.assertEqual(tp.effective_overrides(profile, 0)["env.depth.mount.pitch_deg"], 28.0)

    def test_phase_beats_the_profile(self):
        profile = self.load({"sensor": "d435_front"}, overrides={"env.depth.noise.disparity_px": 0.1},
                            phase_overrides={"env.depth.noise.disparity_px": 0.2})
        self.assertEqual(tp.effective_overrides(profile, 0)["env.depth.noise.disparity_px"], 0.1)
        self.assertEqual(tp.effective_overrides(profile, 1)["env.depth.noise.disparity_px"], 0.2)

    def test_trailing_cli_override_comes_last(self):
        cmd = tp.build_batched_command(self.load({"sensor": "d435_front"}), 0,
                                       cli_overrides=["env.depth.mount.pitch_deg=30"])
        self.assertIn("env.depth.mount.pitch_deg=23.0", cmd)
        self.assertEqual(cmd[-1], "env.depth.mount.pitch_deg=30")


class Architecture(_Base):
    def test_camera_settings_are_forwarded_to_play_and_sim2sim(self):
        arch = tp.arch_overrides(self.load({"sensor": "d435_front"}), 0)
        for key in ("env.depth.backend", "env.depth.mount.x", "env.depth.image.width", "env.depth.range.far"):
            self.assertIn(key, arch)

    def test_training_randomisation_is_not_forwarded(self):
        arch = tp.arch_overrides(self.load({"sensor": "d435_front"}), 0)
        self.assertFalse([k for k in arch if "noise" in k or "latency" in k], arch)

    def test_a_phase_may_not_change_the_image_size(self):
        self.refused("env.depth.image.width", {"sensor": "d435_front"}, phase_overrides={"env.depth.image.width": 212})

    def test_a_phase_may_not_move_the_camera(self):
        self.refused("env.depth.mount.x", {"sensor": "d435_front"}, phase_overrides={"env.depth.mount.x": 0.31})

    def test_a_phase_may_change_the_noise_and_the_latency(self):
        self.load({"sensor": "d435_front"},
                  phase_overrides={"env.depth.noise.disparity_px": 0.2, "env.depth.timing.latency_ms": [60.0, 160.0]})


class Cli(_Base):
    def run_main(self, *argv: str) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(tp.main(list(argv)), 0)
        return out.getvalue()

    def test_depth_backend_flag_beats_the_profile(self):
        out = self.run_main("--profile", self.path({"sensor": "d435_front"}), "--depth_backend", "rtx",
                            "--print_overrides")
        self.assertIn("env.depth.backend=rtx", out.split())

    def test_sensor_flag_beats_the_profile(self):
        with open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "common", "sensors", "d435_front.yaml")) as f:
            sensor = yaml.safe_load(f)
        sensor["mount"]["pitch_deg"] = 31.0
        f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        self.addCleanup(os.unlink, f.name)
        with f:
            yaml.safe_dump(sensor, f)
        out = self.run_main("--profile", self.path({"sensor": "d435_front"}), "--sensor", f.name, "--print_overrides")
        self.assertIn("env.depth.mount.pitch_deg=31.0", out.split())

    def test_dry_run_shows_the_camera(self):
        out = self.run_main("--profile", self.path({"sensor": "d435_front"}), "--dry_run")
        self.assertIn(f"--task {VISION_TASK}", out)
        self.assertIn("env.depth.mount.pitch_deg=23.0", out)

    def test_camera_flags_on_a_blind_profile_are_refused(self):
        for flags in (["--depth_backend", "rtx"], ["--sensor", "d435_front"]):
            with self.assertRaisesRegex(tp.ProfileError, "perception"):
                tp.main(["--profile", self.path(), "--dry_run", *flags])

    def test_camera_cli_override_on_a_blind_profile_is_refused(self):
        with self.assertRaisesRegex(tp.ProfileError, "perception"):
            tp.main(["--profile", self.path(), "--dry_run", "env.depth.mount.pitch_deg=30"])

    def test_print_task(self):
        self.assertEqual(self.run_main("--profile", self.path(), "--print_task").strip(), tp.DEFAULT_TASK)
        self.assertEqual(self.run_main("--profile", self.path({"sensor": "d435_front"}), "--print_task").strip(),
                         VISION_TASK)


if __name__ == "__main__":
    unittest.main()
