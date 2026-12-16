# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Foot-clearance reward maths (mdp/gait_math.py) -- needs torch only, no Isaac Sim / Kit.

Skipped on an interpreter without torch; run in the container (Isaac Sim's python has it):
    /workspace/isaaclab/_isaac_sim/python.sh -m pytest src/env/tests/test_gait_rewards.py
"""

import importlib.util
import math
import os
import unittest

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

MDP = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp")


def _load_gait_math():
    # Loaded by file path: importing the mdp package would pull in isaaclab (and pxr), which this must not need.
    spec = importlib.util.spec_from_file_location("gait_math", os.path.join(MDP, "gait_math.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gm = _load_gait_math() if torch is not None else None

TARGET, REST, SCALE = 0.07, 0.022, 0.1


def _pen(z, v):
    """Penalty for a single env whose four feet all have height z and speed v."""
    foot_z = torch.full((1, 4), float(z))
    foot_v = torch.full((1, 4), float(v))
    return float(gm.swing_clearance_penalty(foot_z, foot_v, TARGET, REST, SCALE)[0])


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class SwingClearancePenalty(unittest.TestCase):
    def test_planted_foot_costs_nothing(self):
        self.assertAlmostEqual(_pen(REST, 0.0), 0.0)

    def test_foot_at_or_above_target_costs_nothing_however_fast(self):
        self.assertAlmostEqual(_pen(TARGET, 2.0), 0.0)
        self.assertAlmostEqual(_pen(0.12, 2.0), 0.0)

    def test_foot_scuffing_along_the_ground_costs_about_one(self):
        self.assertGreater(_pen(REST, 1.0), 0.99)

    def test_a_skimming_foot_costs_more_than_a_lifted_foot(self):
        # iter4's skim height (0.03) vs a clean 5 cm swing (0.06), same horizontal speed
        self.assertGreater(_pen(0.03, 0.5), 3 * _pen(0.06, 0.5))

    def test_penalty_is_monotone_in_height_and_in_speed(self):
        heights = [_pen(z, 0.5) for z in (0.022, 0.03, 0.04, 0.05, 0.06, 0.07)]
        self.assertEqual(heights, sorted(heights, reverse=True))
        speeds = [_pen(0.03, v) for v in (0.0, 0.05, 0.1, 0.3, 1.0)]
        self.assertEqual(speeds, sorted(speeds))

    def test_below_rest_height_is_clamped_to_one(self):
        # penetration or a numerical dip below the ground must not blow the term past 1
        self.assertLessEqual(_pen(-0.05, 5.0), 1.0)

    def test_mean_over_feet_and_batch_shape(self):
        z = torch.tensor([[REST, TARGET, TARGET, TARGET], [REST, REST, REST, REST]])
        v = torch.full((2, 4), 5.0)
        out = gm.swing_clearance_penalty(z, v, TARGET, REST, SCALE)
        self.assertEqual(tuple(out.shape), (2,))
        self.assertAlmostEqual(float(out[0]), 0.25, places=3)  # one of four feet dragging
        self.assertAlmostEqual(float(out[1]), 1.0, places=3)  # all four dragging

    def test_target_must_exceed_rest(self):
        z = torch.zeros(1, 4)
        with self.assertRaises(ValueError):
            gm.swing_clearance_penalty(z, z, 0.02, 0.022, 0.1)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class VelocityGate(unittest.TestCase):
    def _gate(self, cmd):
        return bool(gm.velocity_gate(torch.tensor([cmd], dtype=torch.float32))[0])

    def test_all_zero_command_is_off(self):
        self.assertFalse(self._gate([0, 0, 0, 0, 0, 0.337]))

    def test_pitch_or_lean_only_command_is_off(self):
        self.assertFalse(self._gate([0, 0, 0, 0.4, 0, 0.337]))
        self.assertFalse(self._gate([0, 0, 0, 0, -0.2, 0.337]))
        self.assertFalse(self._gate([0, 0, 0, 0.5, 0.2, 0.28]))

    def test_height_only_command_is_off(self):
        self.assertFalse(self._gate([0, 0, 0, 0, 0, 0.38]))

    def test_each_velocity_component_turns_it_on(self):
        self.assertTrue(self._gate([0.3, 0, 0, 0, 0, 0.337]))
        self.assertTrue(self._gate([0, -0.3, 0, 0, 0, 0.337]))
        self.assertTrue(self._gate([0, 0, 0.3, 0, 0, 0.337]))  # yaw-only counts as locomoting

    def test_below_slider_resolution_is_off(self):
        self.assertFalse(self._gate([0.005, 0, 0, 0, 0, 0.337]))

    def test_five_wide_command_buffer_works(self):
        out = gm.velocity_gate(torch.tensor([[0.0, 0, 0, 0.3, 0.1], [0.2, 0, 0, 0, 0]]))
        self.assertEqual(out.tolist(), [False, True])


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class FootLiftKernel(unittest.TestCase):
    def _k(self, z, min_height, std):
        return float(gm.foot_lift_kernel(torch.tensor([[z]]), min_height, std)[0, 0])

    def test_matches_the_original_inline_formula(self):
        # foot_lift_exp used exp(clamp(z - min_height, max=0) / std); the refactor must not change a bit of it.
        z = torch.linspace(0.0, 0.2, 41).reshape(1, -1)
        for min_height, std in ((0.03, 0.1), (0.05, 0.1), (0.07, 0.03)):
            want = torch.exp(torch.clamp(z - min_height, max=0.0) / std)
            self.assertTrue(torch.equal(gm.foot_lift_kernel(z, min_height, std), want))

    def test_iter4_setting_is_saturated_for_a_skimming_foot(self):
        # the diagnosis: a foot resting on the floor (centre 0.022) already scored 0.92 of the maximum
        self.assertAlmostEqual(self._k(0.022, 0.03, 0.1), math.exp(-0.08), places=4)
        self.assertGreater(self._k(0.022, 0.03, 0.1), 0.9)

    def test_repaired_setting_separates_skimming_from_lifting(self):
        skim = self._k(0.03, 0.07, 0.03)
        lifted = self._k(0.07, 0.07, 0.03)
        self.assertAlmostEqual(lifted, 1.0)
        self.assertLess(skim, 0.3)

    def test_saturates_at_one_above_the_threshold(self):
        self.assertAlmostEqual(self._k(0.5, 0.07, 0.03), 1.0)

    def test_gating_the_lift_reward_zeros_non_locomoting_envs(self):
        # how foot_lift_exp applies the gate: reward * velocity_gate(command)
        reward = torch.full((3,), 0.8)
        cmd = torch.tensor([[0.0, 0, 0, 0.4, 0.1, 0.337], [0.0, 0, 0.5, 0, 0, 0.337], [0.4, 0, 0, 0.2, 0, 0.337]])
        gated = reward * gm.velocity_gate(cmd).float()
        self.assertEqual(gated.tolist(), [0.0, torch.tensor(0.8).item(), torch.tensor(0.8).item()])


if __name__ == "__main__":
    unittest.main()
