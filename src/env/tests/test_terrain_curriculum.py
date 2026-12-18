# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain-level decision and command limits (mdp/terrain_curriculum_math.py) -- torch only."""

import importlib.util
import os
import unittest

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

MDP = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp")


def _load():
    spec = importlib.util.spec_from_file_location("tcm", os.path.join(MDP, "terrain_curriculum_math.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = _load() if torch is not None else None


def _t(*v):
    return torch.tensor(v, dtype=torch.float)


def _b(*v):
    return torch.tensor(v, dtype=torch.bool)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class Progress(unittest.TestCase):
    def test_walking_the_command_covers_it(self):
        cmd, got = m.progress_step(_t(0.5, 0.0).reshape(1, 2), _t(0.5, 0.0).reshape(1, 2), 0.02)
        self.assertAlmostEqual(float(cmd[0]), 0.01)
        self.assertAlmostEqual(float(got[0]), 0.01)

    def test_walking_backwards_covers_negative_distance(self):
        _, got = m.progress_step(_t(0.5, 0.0).reshape(1, 2), _t(-0.5, 0.0).reshape(1, 2), 0.02)
        self.assertLess(float(got[0]), 0.0)

    def test_standing_command_has_no_progress(self):
        cmd, got = m.progress_step(_t(0.0, 0.0).reshape(1, 2), _t(0.3, 0.1).reshape(1, 2), 0.02)
        self.assertEqual((float(cmd[0]), float(got[0])), (0.0, 0.0))

    def test_sideways_motion_does_not_count_for_a_forward_command(self):
        _, got = m.progress_step(_t(0.5, 0.0).reshape(1, 2), _t(0.0, 0.5).reshape(1, 2), 0.02)
        self.assertAlmostEqual(float(got[0]), 0.0)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class LevelMove(unittest.TestCase):
    def _move(self, survived, commanded, covered):
        up, down = m.level_move(_b(survived), _t(commanded), _t(covered))
        return bool(up[0]), bool(down[0])

    def test_good_walker_goes_up(self):
        self.assertEqual(self._move(True, 10.0, 9.0), (True, False))

    def test_walks_well_then_turns_back_still_goes_up(self):
        # the per-step progress already credits the commanded direction, so a turn back leaves a high fraction
        self.assertEqual(self._move(True, 10.0, 8.5), (True, False))

    def test_fall_goes_down(self):
        self.assertEqual(self._move(False, 10.0, 10.0), (False, True))

    def test_slow_survivor_goes_down(self):
        self.assertEqual(self._move(True, 10.0, 4.0), (False, True))

    def test_in_between_stays(self):
        self.assertEqual(self._move(True, 10.0, 6.5), (False, False))

    def test_standing_survivor_stays_but_a_standing_faller_goes_down(self):
        self.assertEqual(self._move(True, 0.5, 0.0), (False, False))
        self.assertEqual(self._move(False, 0.5, 0.0), (False, True))


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class LimitCommand(unittest.TestCase):
    CMD = torch.tensor([[-1.0, 0.8, 0.5, 0.6, -0.3, 0.337]]) if torch is not None else None

    def test_flat_tiles_are_untouched(self):
        out = m.limit_command(self.CMD, _b(False))
        self.assertTrue(torch.equal(out, self.CMD))

    def test_off_flat_caps_back_and_side_and_scales_angles(self):
        out = m.limit_command(self.CMD, _b(True))[0].tolist()
        self.assertAlmostEqual(out[0], -0.3)
        self.assertAlmostEqual(out[1], 0.3)
        self.assertAlmostEqual(out[2], 0.5)
        self.assertAlmostEqual(out[3], 0.18)
        self.assertAlmostEqual(out[4], -0.09)
        self.assertAlmostEqual(out[5], 0.337)

    def test_forward_speed_is_not_limited_and_input_unchanged(self):
        cmd = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.337]])
        before = cmd.clone()
        self.assertEqual(float(m.limit_command(cmd, _b(True))[0, 0]), 1.0)
        self.assertTrue(torch.equal(cmd, before))


if __name__ == "__main__":
    unittest.main()
