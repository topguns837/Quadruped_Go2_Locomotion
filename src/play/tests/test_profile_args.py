# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""play.py --profile: expands a training profile into the task, checkpoint and camera arguments play already takes.

    python3 -m pytest src/play/tests/test_profile_args.py
"""

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import profile_args as pa  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ITER5_RUN = os.path.join(REPO, "logs", "rsl_rl", "go2_kp40_iter5_gait_yaw", "run_iter5_gait_yaw")


class Blind(unittest.TestCase):
    def test_without_the_flag_nothing_changes(self):
        argv = ["--task=Foo", "--num_envs", "1", "env.x=1"]
        self.assertEqual(pa.expand(argv), argv)

    def test_task_and_run_folder_come_from_the_profile(self):
        self.assertEqual(
            pa.expand(["--profile", "iter5_gait_yaw"]),
            ["--task=Quadruped-Locomotion-Go2-Play", "--checkpoint", ITER5_RUN],
        )

    def test_equals_form(self):
        self.assertEqual(pa.expand(["--profile=iter5_gait_yaw"]), pa.expand(["--profile", "iter5_gait_yaw"]))

    def test_no_training_overrides_leak_into_play(self):
        """The input layer and gains come from the run's recorded params/env.yaml."""
        self.assertFalse([a for a in pa.expand(["--profile", "iter5_gait_yaw"]) if a.startswith(("env.", "agent."))])

    def test_other_arguments_are_kept(self):
        out = pa.expand(["--num_envs", "1", "--profile", "iter5_gait_yaw", "--headless"])
        self.assertEqual(out[-3:], ["--num_envs", "1", "--headless"])


class ExplicitArgumentsWin(unittest.TestCase):
    def test_task(self):
        for given in (["--task", "Mine"], ["--task=Mine"]):
            out = pa.expand(["--profile", "iter5_gait_yaw", *given])
            self.assertNotIn("--task=Quadruped-Locomotion-Go2-Play", out)

    def test_anything_that_selects_a_checkpoint(self):
        for given in (
            ["--checkpoint", "a.pt"], ["--checkpoint=a.pt"], ["--load_run", "r"], ["--experiment_name", "e"],
            ["agent.experiment_name=e"], ["--deploy_profile", "go2_locomotion"], ["--use_pretrained_checkpoint"],
        ):
            with self.subTest(given=given):
                self.assertNotIn(ITER5_RUN, pa.expand(["--profile", "iter5_gait_yaw", *given]))


class Depth(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        self.addCleanup(os.unlink, f.name)
        with f:
            f.write("experiment_name: e\nrun_dir: r\nnum_phases: 1\nperception: {sensor: d435_front}\n"
                    "phases: [{name: a, iterations: 1}]\n")
        self.path = f.name

    def test_vision_play_task(self):
        self.assertIn("--task=Quadruped-Locomotion-Go2-Rough-Vision-Play", pa.expand(["--profile", self.path]))

    def test_camera_overrides_are_added(self):
        out = pa.expand(["--profile", self.path])
        self.assertIn("env.depth.mount.pitch_deg=23.0", out)
        self.assertIn("env.depth.backend=raycast", out)

    def test_a_user_override_replaces_the_profile_value(self):
        out = pa.expand(["--profile", self.path, "env.depth.mount.pitch_deg=30"])
        self.assertEqual([a for a in out if "pitch_deg" in a], ["env.depth.mount.pitch_deg=30"])


class Errors(unittest.TestCase):
    def test_unknown_profile(self):
        with self.assertRaisesRegex(pa.ProfileArgError, "no_such_profile"):
            pa.expand(["--profile", "no_such_profile"])

    def test_missing_value(self):
        with self.assertRaisesRegex(pa.ProfileArgError, "needs a value"):
            pa.expand(["--profile"])


if __name__ == "__main__":
    unittest.main()
