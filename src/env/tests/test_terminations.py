# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stuck-foot and topple termination maths (mdp/termination_math.py) -- torch only, no Isaac Sim."""

import importlib.util
import os
import unittest

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

_PATH = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp", "termination_math.py")


def _load():
    spec = importlib.util.spec_from_file_location("termination_math", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(torch is None, "torch not available")
class FootStuck(unittest.TestCase):
    def setUp(self):
        self.m = _load()
        # 3 envs x 4 feet; env 0: a foot 12 cm down and still, commanded; env 1: same but not commanded; env 2: foot moving
        self.height = torch.tensor([[0.0, 0.0, 0.0, -0.12], [0.0, 0.0, 0.0, -0.12], [0.0, 0.0, 0.0, -0.12]])
        self.vel = torch.zeros(3, 4, 2)
        self.vel[2, 3] = torch.tensor([0.5, 0.0])
        self.cmd = torch.tensor([[0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])

    def mask(self, on_gap=None, **kw):
        args = {"depth_below_m": 0.08, "max_foot_speed": 0.1, "min_command": 0.1}
        args.update(kw)
        return self.m.foot_stuck_mask(self.height, self.vel, self.cmd, on_gap=on_gap, **args)

    def test_stuck_only_when_down_still_and_commanded(self):
        self.assertEqual(self.mask().tolist(), [True, False, False])

    def test_shallow_foot_is_not_stuck(self):
        self.height[0, 3] = -0.05
        self.assertFalse(self.mask()[0])

    def test_only_feet_on_a_gaps_tile_count(self):
        """A foot at the base of a step riser also reads 'below the ground around it'; the gap mask keeps it from counting."""
        on_gap = torch.zeros(3, 4, dtype=torch.bool)
        assert self.mask(on_gap=on_gap).tolist() == [False, False, False]
        on_gap[0, 3] = True
        assert self.mask(on_gap=on_gap).tolist() == [True, False, False]

    def test_counter_counts_then_resets(self):
        c = torch.zeros(3, dtype=torch.long)
        for _ in range(3):
            c = self.m.update_stuck_counter(c, self.mask())
        self.assertEqual(c.tolist(), [3, 0, 0])
        c = self.m.update_stuck_counter(c, torch.zeros(3, dtype=torch.bool))
        self.assertEqual(c.tolist(), [0, 0, 0])


@unittest.skipIf(torch is None, "torch not available")
class Toppled(unittest.TestCase):
    def setUp(self):
        self.m = _load()
        # (N=3, history=2, thighs=4, xyz): env 0 and 2 have a thigh touching, env 1 none
        self.f = torch.zeros(3, 2, 4, 3)
        self.f[0, 1, 2, 2] = 20.0
        self.f[2, 0, 1, 2] = 20.0

    def test_needs_contact_and_tilt(self):
        upright, sideways = torch.tensor([-1.0, -1.0, -1.0]), torch.tensor([-0.1, -0.1, -0.1])
        self.assertEqual(self.m.toppled_mask(self.f, upright, -0.5, 1.0).tolist(), [False, False, False])
        self.assertEqual(self.m.toppled_mask(self.f, sideways, -0.5, 1.0).tolist(), [True, False, True])

    def test_tilt_cos_one_is_a_pure_contact_trigger(self):
        upright = torch.tensor([-1.0, -1.0, -1.0])
        self.assertEqual(self.m.toppled_mask(self.f, upright, -2.0, 1.0).tolist(), [True, False, True])

    def test_light_touch_ignored(self):
        self.f[0, 1, 2, 2] = 0.5
        self.assertFalse(self.m.toppled_mask(self.f, torch.tensor([0.0] * 3), -0.5, 1.0)[0])


if __name__ == "__main__":
    unittest.main()
