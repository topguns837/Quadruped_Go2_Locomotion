# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The D435 model shown on the robot: its frame must be the depth sensor's frame.

The asset's origin is the depth origin (left imager) with +X the viewing direction and +Z up, so placing it with the
sensor file's mount puts the model exactly on the sensor. Needs ``pxr`` (USD); skipped where it is not importable.
"""

import os
import unittest

try:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
except ImportError:
    Usd = None

ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quadruped_go2_locomotion", "resources", "d435",
                     "d435.usd")


@unittest.skipIf(Usd is None, "pxr (USD) not importable on this interpreter")
class D435Asset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(ASSET)
        cache = UsdGeom.XformCache()
        cls.meshes = {}
        for prim in cls.stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                m = cache.GetLocalToWorldTransform(prim)
                pts = [m.Transform(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
                cls.meshes[prim.GetName()] = [(min(p[i] for p in pts), max(p[i] for p in pts)) for i in range(3)]

    def centre(self, name, axis):
        lo, hi = self.meshes[name][axis]
        return (lo + hi) / 2

    def test_metres_and_z_up(self):
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(self.stage), 1.0)
        self.assertEqual(UsdGeom.GetStageUpAxis(self.stage), "Z")

    def test_no_transform_is_baked_in(self):
        for prim in self.stage.Traverse():
            if prim.IsA(UsdGeom.Xformable):
                self.assertEqual(UsdGeom.Xformable(prim).GetOrderedXformOps(), [], str(prim.GetPath()))

    def test_left_imager_is_on_the_optical_axis(self):
        self.assertAlmostEqual(self.centre("left_imager", 1), 0.0, delta=0.002)
        self.assertAlmostEqual(self.centre("left_imager", 2), 0.0, delta=0.002)

    def test_right_imager_is_one_baseline_to_the_right(self):
        self.assertAlmostEqual(self.centre("right_imager", 1), -0.050, delta=0.002)

    def test_colour_imager_is_on_the_left(self):
        self.assertAlmostEqual(self.centre("colour_imager", 1), 0.015, delta=0.002)

    def test_front_plate_is_4_3_mm_ahead_of_the_depth_origin(self):
        self.assertAlmostEqual(self.meshes["housing"][0][1], 0.0043, delta=0.0003)

    def test_housing_has_the_datasheet_size(self):
        size = [hi - lo for lo, hi in self.meshes["housing"]]
        for got, want in zip(size, (0.02505, 0.090, 0.025)):
            self.assertAlmostEqual(got, want, delta=0.001)

    def test_the_imagers_face_forward(self):
        for name in ("left_imager", "right_imager", "colour_imager"):
            lo, hi = self.meshes[name][0]
            self.assertGreater(hi, -0.010, name)

    def test_every_mesh_has_a_material(self):
        for prim in self.stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                self.assertTrue(material, str(prim.GetPath()))

    def test_it_is_visual_only(self):
        for prim in self.stage.Traverse():
            self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI), str(prim.GetPath()))
            self.assertFalse(prim.HasAPI(UsdPhysics.RigidBodyAPI), str(prim.GetPath()))


if __name__ == "__main__":
    unittest.main()
