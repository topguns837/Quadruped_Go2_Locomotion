# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The depth ablation wrapper of play / eval (policy_interface.ablate_depth): torch + tensordict only, no Isaac Sim."""

import os
import sys
import unittest

try:
    import torch
    from tensordict import TensorDict
except Exception:  # noqa: BLE001
    torch = None

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


@unittest.skipIf(torch is None, "torch / tensordict not available")
class AblateDepth(unittest.TestCase):
    def setUp(self):
        import policy_interface as pi

        self.pi = pi
        self.seen = []
        self.obs = TensorDict(
            {"policy": torch.ones(6, 3), "depth": torch.arange(6, dtype=torch.float32)[:, None].repeat(1, 4) + 1.0}, batch_size=[6]
        )

        def policy(obs):
            self.seen.append(obs.clone())
            return obs["policy"].sum(-1)

        self.policy = policy

    def test_zero_blanks_only_the_depth_group_and_leaves_the_input_alone(self):
        before = self.obs["depth"].clone()
        out = self.pi.ablate_depth(self.policy, "depth", "zero")(self.obs)
        self.assertTrue(torch.equal(self.seen[0]["depth"], torch.zeros(6, 4)))
        self.assertTrue(torch.equal(self.seen[0]["policy"], torch.ones(6, 3)))
        self.assertTrue(torch.equal(self.obs["depth"], before))  # not changed in place
        self.assertEqual(out.shape, (6,))

    def test_shuffle_gives_each_robot_another_robots_picture_in_the_same_range(self):
        self.pi.ablate_depth(self.policy, "depth", "shuffle")(self.obs)
        got, had = self.seen[0]["depth"], self.obs["depth"]
        self.assertFalse(torch.equal(got, had))
        self.assertTrue(torch.equal(got.sort(dim=0).values, had.sort(dim=0).values))  # same values, other robots
        self.assertTrue(all(not torch.equal(got[i], had[i]) for i in range(6)))

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.pi.ablate_depth(self.policy, "depth", "blur")


if __name__ == "__main__":
    unittest.main()
