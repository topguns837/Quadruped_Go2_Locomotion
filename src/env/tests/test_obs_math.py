# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation maths (mdp/obs_math.py) -- needs torch only, no Isaac Sim / Kit.

``command_obs`` is what lets a training profile choose how many command columns the network sees: 6 (lin_x, lin_y, ang_z,
pitch, lean, height) for the stacked policy, 5 (no height) for iter4. Run in the container (Isaac Sim's python has torch):
    /workspace/isaaclab/_isaac_sim/python.sh -m pytest src/env/tests/test_obs_math.py
"""

import importlib.util
import os
import unittest

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

MDP = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp")


def _load(name):
    # Loaded by file path: importing the mdp package would pull in isaaclab (and pxr), which this must not need.
    spec = importlib.util.spec_from_file_location(name, os.path.join(MDP, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class CommandObs(unittest.TestCase):
    def setUp(self):
        self.om = _load("obs_math")
        self.cmd6 = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.337], [1.0, -1.0, 0.5, -0.6, 0.3, 0.28]])

    def test_six_is_the_identity(self):
        self.assertTrue(torch.equal(self.om.command_obs(self.cmd6, 6), self.cmd6))

    def test_five_drops_only_the_height_column(self):
        out = self.om.command_obs(self.cmd6, 5)
        self.assertEqual(tuple(out.shape), (2, 5))
        self.assertTrue(torch.equal(out, self.cmd6[:, :5]))

    def test_five_wide_buffer_with_five_requested_is_the_identity(self):
        cmd5 = self.cmd6[:, :5]
        self.assertTrue(torch.equal(self.om.command_obs(cmd5, 5), cmd5))

    def test_asking_for_more_columns_than_the_buffer_has_is_an_error(self):
        with self.assertRaises(ValueError):
            self.om.command_obs(self.cmd6[:, :5], 6)

    def test_other_widths_are_rejected(self):
        for bad in (0, 3, 4, 7, -1):
            with self.subTest(command_dim=bad), self.assertRaises(ValueError):
                self.om.command_obs(self.cmd6, bad)

    def test_the_result_is_a_copy_not_a_view_of_the_command_buffer(self):
        out = self.om.command_obs(self.cmd6, 5)
        out += 100.0  # the observation manager noises / clips in place; the command buffer must not change
        self.assertAlmostEqual(float(self.cmd6[0, 0]), 0.1)

    def test_per_frame_width_matches_the_two_policies(self):
        # 3 ang_vel + 3 gravity + <cmd> + 12 joint_pos + 12 joint_vel + 12 last_action
        for command_dim, per_frame in ((5, 47), (6, 48)):
            with self.subTest(command_dim=command_dim):
                self.assertEqual(self.om.command_obs(self.cmd6, command_dim).shape[1] + 3 + 3 + 12 + 12 + 12, per_frame)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class PinningTheHeightCommand(unittest.TestCase):
    """How a profile removes the height command without a None-valued Hydra override (a type change Hydra refuses)."""

    def test_a_degenerate_range_gives_exactly_that_height_for_every_env(self):
        hc = _load("height_command")
        h = hc.sample_target_height(2000, (0.337, 0.337), nominal=0.5, device="cpu")
        self.assertTrue(torch.equal(h, torch.full((2000,), 0.337)))


class JointVelFilterOff(unittest.TestCase):
    """cutoff_hz 0.0 (a float, so Hydra can set it) means 'no EMA'; None means the same."""

    def setUp(self):
        self.of = _load("obs_filters")

    def test_zero_and_none_disable_the_filter(self):
        self.assertIsNone(self.of.filter_alpha(0.0, 0.02))
        self.assertIsNone(self.of.filter_alpha(None, 0.02))

    def test_a_positive_cutoff_gives_the_one_pole_alpha(self):
        self.assertAlmostEqual(self.of.filter_alpha(10.0, 0.02), self.of.alpha_from_cutoff(10.0, 0.02))

    def test_a_negative_cutoff_is_an_error_not_silently_off(self):
        with self.assertRaises(ValueError):
            self.of.filter_alpha(-5.0, 0.02)


if __name__ == "__main__":
    unittest.main()
