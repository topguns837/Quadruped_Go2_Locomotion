# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Foot COM positions from link poses + a cached COM offset (mdp/foot_pose.py) -- torch only, no Isaac Sim."""

import importlib.util
import math
import os
import unittest

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

_PATH = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp", "foot_pose.py")


def _load():
    spec = importlib.util.spec_from_file_location("foot_pose", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _quat_z(angle):
    return [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]


class FakeData:
    """Counts reads of the slow COM offsets (a PhysX get_coms call) and serves link poses."""

    def __init__(self, link_pos, link_quat, com_b):
        self.body_link_pos_w = link_pos
        self.body_link_quat_w = link_quat
        self._com_b = com_b
        self.com_reads = 0

    @property
    def body_com_pos_b(self):
        self.com_reads += 1
        return self._com_b


class FakeAsset:
    def __init__(self, data):
        self.data = data


@unittest.skipIf(torch is None, "needs torch")
class FootPoseTests(unittest.TestCase):
    def setUp(self):
        self.fp = _load()

    def _asset(self, n=3, bodies=6):
        g = torch.Generator().manual_seed(0)
        pos = torch.randn(n, bodies, 3, generator=g)
        ang = torch.randn(n, bodies, generator=g)
        quat = torch.tensor([[_quat_z(a.item()) for a in row] for row in ang])
        com = 0.05 * torch.randn(n, bodies, 3, generator=g)
        return FakeAsset(FakeData(pos, quat, com)), pos, quat, com

    def test_identity_rotation_just_adds_the_offset(self):
        asset, pos, _, com = self._asset()
        asset.data.body_link_quat_w = torch.tensor([1.0, 0, 0, 0]).expand(3, 6, 4).clone()
        out = self.fp.body_com_pos_w(asset, [1, 3])
        self.assertTrue(torch.allclose(out, pos[:, [1, 3]] + com[:, [1, 3]], atol=1e-6))

    def test_yaw_rotation_turns_the_offset(self):
        asset, pos, _, _ = self._asset(n=1, bodies=1)
        asset.data.body_link_quat_w = torch.tensor([[_quat_z(math.pi / 2)]])
        asset.data._com_b = torch.tensor([[[1.0, 0.0, 0.5]]])
        asset.data.body_link_pos_w = torch.zeros(1, 1, 3)
        out = self.fp.body_com_pos_w(asset, [0])
        self.assertTrue(torch.allclose(out, torch.tensor([[[0.0, 1.0, 0.5]]]), atol=1e-6))

    def test_matches_the_reference_rotation_on_random_poses(self):
        asset, pos, quat, com = self._asset(n=5, bodies=8)
        ids = [0, 2, 5, 7]
        out = self.fp.body_com_pos_w(asset, ids)
        # reference: rotation matrix about z (the test quaternions are pure yaw)
        yaw = 2 * torch.atan2(quat[..., 3], quat[..., 0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        ref = torch.stack(
            [pos[..., 0] + c * com[..., 0] - s * com[..., 1], pos[..., 1] + s * com[..., 0] + c * com[..., 1],
             pos[..., 2] + com[..., 2]], dim=-1)[:, ids]
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))

    def test_the_slow_offset_read_happens_once_per_asset_and_body_set(self):
        asset, *_ = self._asset()
        for _ in range(10):
            self.fp.body_com_pos_w(asset, [1, 2, 3, 4])
        self.assertEqual(asset.data.com_reads, 1)

    def test_link_poses_are_read_fresh_every_call(self):
        asset, pos, _, _ = self._asset()
        a = self.fp.body_com_pos_w(asset, [1])
        asset.data.body_link_pos_w = pos + 1.0
        b = self.fp.body_com_pos_w(asset, [1])
        self.assertTrue(torch.allclose(b - a, torch.ones_like(a), atol=1e-5))

    def test_the_cached_offset_does_not_alias_the_live_buffer(self):
        asset, _, _, com = self._asset()
        first = self.fp.body_com_pos_w(asset, [1]).clone()
        asset.data._com_b.zero_()
        self.assertTrue(torch.allclose(self.fp.body_com_pos_w(asset, [1]), first))


if __name__ == "__main__":
    unittest.main()
