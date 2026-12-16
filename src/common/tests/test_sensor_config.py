# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera sensor files (src/common/sensors/<name>.yaml): loading, validation and scaling of the intrinsics.

Pure Python + yaml, so it runs on any interpreter:  python3 -m pytest src/common/tests/test_sensor_config.py
"""

import copy
import math
import os
import sys
import tempfile
import unittest

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sensor_config as sc  # noqa: E402


def shipped() -> dict:
    with open(sc.resolve_sensor_path("d435_front")) as f:
        return yaml.safe_load(f)


class ShippedSensorTests(unittest.TestCase):
    def setUp(self):
        self.sensor = sc.load_sensor("d435_front")

    def test_mount_is_the_planned_starting_pose(self):
        self.assertEqual(
            self.sensor["mount"],
            {"x": 0.29, "y": 0.0175, "z": 0.1225, "roll_deg": 0.0, "pitch_deg": 23.0, "yaw_deg": 0.0},
        )

    def test_policy_image_is_106_by_60(self):
        self.assertEqual((self.sensor["image"]["width"], self.sensor["image"]["height"]), (106, 60))

    def test_nominal_horizontal_fov_is_87_degrees(self):
        k = self.sensor["intrinsics"]
        self.assertAlmostEqual(2 * math.degrees(math.atan(k["width"] / (2 * k["fx"]))), 87.0, delta=0.1)

    def test_range_and_latency(self):
        self.assertEqual(self.sensor["range"], {"near": 0.28, "far": 2.0})
        self.assertEqual(self.sensor["timing"]["latency_ms"], [40.0, 140.0])

    def test_stereo_noise_parameters(self):
        self.assertEqual(self.sensor["noise"], {"disparity_px": 0.08, "baseline_m": 0.05})


class PathTests(unittest.TestCase):
    def test_a_name_resolves_into_the_sensors_folder(self):
        path = sc.resolve_sensor_path("d435_front")
        self.assertTrue(path.endswith(os.path.join("src", "common", "sensors", "d435_front.yaml")), path)

    def test_a_yaml_path_is_used_as_is(self):
        self.assertEqual(sc.resolve_sensor_path("/x/my_cam.yaml"), "/x/my_cam.yaml")

    def test_unknown_name_lists_the_available_sensors(self):
        with self.assertRaisesRegex(sc.SensorError, "d435_back.*available.*d435_front"):
            sc.load_sensor("d435_back")


class ValidationTests(unittest.TestCase):
    def load(self, edit):
        raw = copy.deepcopy(shipped())
        edit(raw)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(raw, f)
            f.flush()
            return sc.load_sensor(f.name)

    def assert_refused(self, edit, message):
        with self.assertRaisesRegex(sc.SensorError, message):
            self.load(edit)

    def test_missing_section(self):
        self.assert_refused(lambda r: r.pop("mount"), "mount")

    def test_missing_field(self):
        self.assert_refused(lambda r: r["mount"].pop("pitch_deg"), "mount.pitch_deg")

    def test_typo_in_a_field(self):
        self.assert_refused(lambda r: r["mount"].update(pich_deg=3.0), "mount.pich_deg")

    def test_unknown_section(self):
        self.assert_refused(lambda r: r.update(colour={}), "colour")

    def test_text_where_a_number_belongs(self):
        self.assert_refused(lambda r: r["mount"].update(x="front"), "mount.x")

    def test_boolean_is_not_a_number(self):
        self.assert_refused(lambda r: r["mount"].update(x=True), "mount.x")

    def test_non_finite_number(self):
        self.assert_refused(lambda r: r["mount"].update(z=float("nan")), "mount.z")

    def test_integers_become_floats_so_hydra_accepts_later_float_overrides(self):
        value = self.load(lambda r: r["mount"].update(pitch_deg=30))["mount"]["pitch_deg"]
        self.assertIs(type(value), float)

    def test_image_size_must_be_a_positive_integer(self):
        self.assert_refused(lambda r: r["image"].update(width=0), "image.width")
        self.assert_refused(lambda r: r["image"].update(height=60.5), "image.height")

    def test_near_must_be_below_far(self):
        self.assert_refused(lambda r: r["range"].update(near=2.5), "near")

    def test_latency_must_be_an_ordered_pair(self):
        self.assert_refused(lambda r: r["timing"].update(latency_ms=[140, 40]), "latency_ms")
        self.assert_refused(lambda r: r["timing"].update(latency_ms=[40]), "latency_ms")
        self.assert_refused(lambda r: r["timing"].update(latency_ms=[-1, 40]), "latency_ms")

    def test_focal_length_must_be_positive(self):
        self.assert_refused(lambda r: r["intrinsics"].update(fx=0), "intrinsics.fx")

    def test_empty_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f, self.assertRaisesRegex(sc.SensorError, "mapping"):
            sc.load_sensor(f.name)


class IntrinsicsTests(unittest.TestCase):
    K = {"width": 848, "height": 480, "fx": 446.8, "fy": 446.8, "cx": 424.0, "cy": 240.0}

    def test_same_size_is_unchanged(self):
        self.assertEqual(sc.intrinsic_matrix(self.K, 848, 480), [446.8, 0.0, 424.0, 0.0, 446.8, 240.0, 0.0, 0.0, 1.0])

    def test_scales_each_axis_by_its_own_factor(self):
        got = sc.intrinsic_matrix(self.K, 106, 60)
        for value, expected in zip(got, [55.85, 0.0, 53.0, 0.0, 55.85, 30.0, 0.0, 0.0, 1.0]):
            self.assertAlmostEqual(value, expected, places=6)

    def test_a_different_aspect_ratio_is_refused(self):
        with self.assertRaisesRegex(sc.SensorError, "aspect"):
            sc.intrinsic_matrix(self.K, 100, 100)


if __name__ == "__main__":
    unittest.main()
