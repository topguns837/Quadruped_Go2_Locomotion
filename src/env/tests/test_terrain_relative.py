# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ground-relative maths (mdp/terrain_relative.py) -- torch only, no Isaac Sim."""

import importlib.util
import math
import os
import unittest

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

MDP = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp")


def _load():
    spec = importlib.util.spec_from_file_location("terrain_relative", os.path.join(MDP, "terrain_relative.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tr = _load() if torch is not None else None
RES = 0.05


def _slope_map(sx, sy, n=200):
    """Height map z = sx*x + sy*y with cell centres at (i+0.5)*RES - n*RES/2 (origin at the map centre)."""
    c = (torch.arange(n) + 0.5) * RES - n * RES / 2
    x, y = torch.meshgrid(c, c, indexing="ij")
    return sx * x + sy * y


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class PlaneFit(unittest.TestCase):
    def _fit(self, hmap, xy, yaw):
        n = hmap.shape[0]
        origin = torch.tensor([-n * RES / 2, -n * RES / 2])
        offs = tr.patch_offsets(0.6, 0.4, 7, 5)
        pts = tr.rotate_offsets(offs, torch.tensor([yaw])) + torch.tensor([xy])[:, None, :]
        z = tr.lookup_height(hmap, origin, RES, pts)
        return tr.fit_plane(offs, z)

    def test_flat_ground(self):
        z0, sx, sy = self._fit(torch.full((200, 200), 0.3), [0.0, 0.0], 0.0)
        self.assertAlmostEqual(float(z0[0]), 0.3, places=5)
        self.assertAlmostEqual(float(sx[0]), 0.0, places=5)

    def test_slope_recovered_at_any_yaw(self):
        # world slope 0.2 along +x. A robot facing yaw has forward slope 0.2*cos(yaw), left slope -0.2*sin(yaw)
        hm = _slope_map(0.2, 0.0)
        for yaw in (0.0, 0.7, math.pi / 2, 2.5, -1.0):
            z0, sx, sy = self._fit(hm, [0.5, 0.2], yaw)
            self.assertAlmostEqual(float(sx[0]), 0.2 * math.cos(yaw), delta=0.01)
            self.assertAlmostEqual(float(sy[0]), -0.2 * math.sin(yaw), delta=0.025)  # nearest-cell sampling staircase
            self.assertAlmostEqual(float(z0[0]), 0.2 * 0.5, delta=0.01)

    def test_uphill_is_nose_up_which_is_negative_euler_pitch(self):
        pitch, roll = tr.ground_pitch_roll(torch.tensor([0.2]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(pitch[0]), -math.atan(0.2), places=5)
        self.assertAlmostEqual(float(roll[0]), 0.0, places=5)
        # ground rising to the left -> left side up -> positive roll
        _, roll = tr.ground_pitch_roll(torch.tensor([0.0]), torch.tensor([0.2]))
        self.assertAlmostEqual(float(roll[0]), math.atan(0.2), places=5)

    def test_tilt_is_clamped(self):
        pitch, _ = tr.ground_pitch_roll(torch.tensor([5.0]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(pitch[0]), -0.4, places=5)

    def test_height_above_plane_flat_is_world_height_difference(self):
        h = tr.height_above_plane(torch.tensor([0.65]), torch.tensor([0.3]), torch.tensor([0.0]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(h[0]), 0.35, places=6)

    def test_height_above_plane_is_along_the_normal(self):
        s = 0.3
        h = tr.height_above_plane(torch.tensor([1.0]), torch.tensor([1.0 - 0.337 / math.cos(math.atan(s))]),
                                  torch.tensor([s]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(h[0]), 0.337, places=5)

    def test_trench_narrower_than_patch_barely_moves_reference(self):
        hm = torch.zeros(200, 200)
        hm[95:105, :] = -0.5  # a 0.5 m wide trench (cells 95..104 -> x in [-0.25, 0.25])
        surface = tr.fill_gaps(hm, torch.ones(200, 200, dtype=torch.bool))  # all cells are a "gap" tile
        self.assertTrue(bool((surface >= 0).all()))
        z0, _, _ = self._fit(surface, [0.0, 0.0], 0.0)
        self.assertAlmostEqual(float(z0[0]), 0.0, places=5)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class Lookup(unittest.TestCase):
    def test_outside_the_map_is_zero(self):
        hm = torch.full((10, 10), 1.0)
        origin = torch.tensor([0.0, 0.0])
        z = tr.lookup_height(hm, origin, RES, torch.tensor([[[5.0, 5.0], [-1.0, 0.1], [0.1, 0.1]]]))
        self.assertEqual(z.tolist(), [[0.0, 0.0, 1.0]])

    def test_cell_indexing(self):
        hm = torch.arange(100, dtype=torch.float).reshape(10, 10)
        origin = torch.tensor([0.0, 0.0])
        z = tr.lookup_height(hm, origin, RES, torch.tensor([[[0.075, 0.125]]]))  # cell (1, 2)
        self.assertEqual(float(z[0, 0]), 12.0)

    def test_local_max_sees_a_step_ahead(self):
        hm = torch.zeros(100, 100)
        hm[60:, :] = 0.1  # step up at x = 3.0 m (origin 0)
        origin = torch.tensor([0.0, 0.0])
        near = tr.local_max_height(hm, origin, RES, torch.tensor([[2.95, 1.0]]), 0.07)
        far = tr.local_max_height(hm, origin, RES, torch.tensor([[2.80, 1.0]]), 0.07)
        self.assertAlmostEqual(float(near[0]), 0.1, places=6)
        self.assertAlmostEqual(float(far[0]), 0.0, places=6)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class EdgeMap(unittest.TestCase):
    def test_step_face_marked_slope_and_bumps_not(self):
        n = 100
        step = torch.zeros(n, n)
        step[:, 50:] = 0.10
        allowed = torch.ones(n, n, dtype=torch.bool)
        e = tr.edge_map(step, allowed, RES)
        self.assertTrue(bool(e[:, 49].all()) and bool(e[:, 50].all()))
        self.assertFalse(bool(e[:, 40].any()) or bool(e[:, 60].any()))
        slope = _slope_map(0.3, 0.0, n)
        self.assertFalse(bool(tr.edge_map(slope, allowed, RES).any()))

    def test_only_allowed_tiles(self):
        n = 100
        step = torch.zeros(n, n)
        step[:, 50:] = 0.10
        self.assertFalse(bool(tr.edge_map(step, torch.zeros(n, n, dtype=torch.bool), RES).any()))

    def test_edge_penalty_fires_only_with_contact_and_level(self):
        edge = torch.tensor([[True, True, False, False]])
        contact = torch.tensor([[True, False, True, False]])
        self.assertEqual(float(tr.edge_contact_count(edge, contact, torch.tensor([5]), 4)[0]), 1.0)
        self.assertEqual(float(tr.edge_contact_count(edge, contact, torch.tensor([2]), 4)[0]), 0.0)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class Stumble(unittest.TestCase):
    def _hist(self, force):  # one foot, T=4 samples, force vector (3,) in sample 2
        h = torch.zeros(1, 4, 4, 3)
        h[0, 2, 0] = torch.tensor(force)
        return h

    def test_flat_slope_and_swing_are_silent(self):
        self.assertEqual(float(tr.stumble(self._hist([0.0, 0.0, 30.0]))[0]), 0.0)
        self.assertEqual(float(tr.stumble(self._hist([30 * 0.3, 0.0, 30.0]))[0]), 0.0)
        self.assertEqual(float(tr.stumble(torch.zeros(1, 4, 4, 3))[0]), 0.0)

    def test_step_face_fires_even_in_one_sample(self):
        self.assertEqual(float(tr.stumble(self._hist([40.0, 0.0, 2.0]))[0]), 1.0)

    def test_light_graze_ignored(self):
        self.assertEqual(float(tr.stumble(self._hist([3.0, 0.0, 0.1]))[0]), 0.0)


@unittest.skipIf(torch is None, "torch not available on this interpreter")
class Heightmap(unittest.TestCase):
    N = 400  # 20 m map, origin at (-10, -10)

    def _map(self, step_x=None, step_h=0.5):
        hm = torch.zeros(self.N, self.N)
        if step_x is not None:  # ground rises by step_h for world x >= step_x
            hm[int((step_x + 10) / RES):, :] = step_h
        return hm

    def _scan(self, hm, yaw, base_z=0.337, xy=(0.0, 0.0)):
        origin = torch.tensor([-10.0, -10.0])
        offs = tr.patch_offsets(*tr.HEIGHTMAP_SHAPE)
        pts = tr.rotate_offsets(offs, torch.tensor([yaw])) + torch.tensor([xy])[:, None, :]
        g = tr.lookup_height(hm, origin, RES, pts)
        return tr.heightmap_values(g, torch.tensor([base_z])).reshape(17, 11)  # (ahead, across)

    def test_width_is_187_and_flat_ground_at_stance_height_is_zero(self):
        v = self._scan(self._map(), 0.0)
        self.assertEqual(v.numel(), 187)
        self.assertTrue(torch.equal(v, torch.zeros(17, 11)))

    def test_step_ahead_shows_in_the_front_rows_when_facing_it(self):
        v = self._scan(self._map(step_x=0.45), 0.0)  # points are 0.1 m apart from -0.8 to 0.8 ahead
        self.assertEqual(float(v[:13].abs().max()), 0.0)  # x <= 0.4: still level
        self.assertTrue(bool((v[13:] > 2.4).all()))  # x >= 0.5: 0.5 m * scale 5 = 2.5 (clipped at 5)

    def test_step_to_the_world_x_side_follows_the_yaw(self):
        hm = self._map(step_x=0.45)
        left = self._scan(hm, math.pi / 2)  # facing +y: the step (at +x) is on the robot's RIGHT
        self.assertTrue(bool((left[:, 0] > 2.4).all()) and float(left[:, 1:].abs().max()) == 0.0)  # only the right-most column
        back = self._scan(hm, math.pi)  # facing -x: the step is behind
        self.assertTrue(bool((back[:4] > 2.4).all()) and float(back[4:].abs().max()) == 0.0)

    def test_clipping_scale_and_outside_the_map(self):
        g = torch.tensor([[0.0, 0.1, -0.1, 3.0, -3.0]])
        v = tr.heightmap_values(g, torch.tensor([0.337]))
        for got, want in zip(v.tolist()[0], [0.0, 0.5, -0.5, 5.0, -5.0]):
            self.assertAlmostEqual(got, want, places=5)

    def test_higher_base_reads_as_lower_ground(self):
        g = torch.zeros(1, 3)
        v = tr.heightmap_values(g, torch.tensor([0.437]))
        self.assertAlmostEqual(float(v[0, 0]), -0.5, places=5)

    def test_foot_clearance_values(self):
        c = tr.foot_clearance_values(torch.tensor([[0.022, 0.122, 0.022 - 0.7, 0.7]]))
        self.assertAlmostEqual(float(c[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(c[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(c[0, 2]), -2.5, places=5)  # clipped at -0.5 m
        self.assertAlmostEqual(float(c[0, 3]), 2.5, places=5)


if __name__ == "__main__":
    unittest.main()
