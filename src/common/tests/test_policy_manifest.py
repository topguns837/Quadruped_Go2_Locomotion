# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``policy_manifest.yaml``: what an exported policy was trained with, and the check that a run matches it.

Pure Python + yaml:  python3 -m pytest src/common/tests/test_policy_manifest.py
"""

import copy
import os
import sys
import tempfile
import unittest

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import policy_manifest as pm  # noqa: E402
import sensor_config as sc  # noqa: E402


def depth_settings() -> dict:
    return {"sensor": "d435_front", "backend": "raycast", **sc.load_sensor("d435_front")}


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.policy = os.path.join(tmp.name, "policy.pt")

    def write(self, depth=None):
        pm.write(self.policy, checkpoint="run/model_99.pt", depth=depth, git_commit="abc1234")

    def read(self) -> dict:
        with open(pm.manifest_path(self.policy)) as f:
            return yaml.safe_load(f)


class WriteTests(_Base):
    def test_it_sits_next_to_the_policy(self):
        self.assertEqual(pm.manifest_path(self.policy), os.path.join(os.path.dirname(self.policy), "policy_manifest.yaml"))

    def test_blind(self):
        self.write()
        self.assertEqual(self.read(), {"kind": "blind", "checkpoint": "run/model_99.pt", "git_commit": "abc1234"})

    def test_depth_records_the_full_sensor_settings(self):
        self.write(depth_settings())
        self.assertEqual(self.read()["kind"], "depth")
        self.assertEqual(self.read()["depth"], depth_settings())


class BlindChecks(_Base):
    def test_an_older_export_without_a_manifest_loads(self):
        pm.check(self.policy, sensor=None)

    def test_a_blind_manifest_loads(self):
        self.write()
        pm.check(self.policy, sensor=None)

    def test_a_blind_policy_with_a_camera_configured_is_refused(self):
        self.write()
        with self.assertRaisesRegex(pm.ManifestError, "blind"):
            pm.check(self.policy, sensor="d435_front")

    def test_an_export_without_a_manifest_and_a_camera_configured_is_refused(self):
        with self.assertRaisesRegex(pm.ManifestError, "no policy_manifest.yaml"):
            pm.check(self.policy, sensor="d435_front")


class DepthChecks(_Base):
    def trained_with(self, section: str, key: str, value):
        settings = copy.deepcopy(depth_settings())
        settings[section][key] = value
        self.write(settings)

    def test_matching_camera(self):
        self.write(depth_settings())
        pm.check(self.policy, sensor="d435_front")

    def test_a_depth_policy_without_a_camera_configured_is_refused(self):
        self.write(depth_settings())
        with self.assertRaisesRegex(pm.ManifestError, "needs a camera"):
            pm.check(self.policy, sensor=None)

    def test_a_moved_camera_is_refused_and_named(self):
        self.trained_with("mount", "pitch_deg", 30.0)
        with self.assertRaisesRegex(pm.ManifestError, r"mount.pitch_deg: trained with 30.0, d435_front has 23.0"):
            pm.check(self.policy, sensor="d435_front")

    def test_a_different_lens_is_refused(self):
        self.trained_with("intrinsics", "fx", 420.0)
        with self.assertRaisesRegex(pm.ManifestError, "intrinsics.fx"):
            pm.check(self.policy, sensor="d435_front")

    def test_a_different_image_size_is_refused(self):
        self.trained_with("image", "width", 212)
        with self.assertRaisesRegex(pm.ManifestError, "image.width"):
            pm.check(self.policy, sensor="d435_front")

    def test_a_different_depth_range_is_refused(self):
        self.trained_with("range", "far", 3.0)
        with self.assertRaisesRegex(pm.ManifestError, "range.far"):
            pm.check(self.policy, sensor="d435_front")

    def test_every_difference_is_reported_at_once(self):
        settings = depth_settings()
        settings["mount"].update(x=0.31, z=0.15)
        self.write(settings)
        with self.assertRaisesRegex(pm.ManifestError, r"(?s)mount.x.*mount.z"):
            pm.check(self.policy, sensor="d435_front")

    def test_training_randomisation_may_differ(self):
        self.trained_with("noise", "disparity_px", 0.3)
        pm.check(self.policy, sensor="d435_front")
        self.trained_with("timing", "latency_ms", [0.0, 10.0])
        pm.check(self.policy, sensor="d435_front")

    def test_the_backend_may_differ(self):
        self.write({**depth_settings(), "backend": "rtx"})
        pm.check(self.policy, sensor="d435_front")

    def test_float_rounding_is_not_a_difference(self):
        self.trained_with("mount", "x", 0.29 + 1e-12)
        pm.check(self.policy, sensor="d435_front")


class BrokenManifests(_Base):
    def test_unreadable(self):
        with open(pm.manifest_path(self.policy), "w") as f:
            f.write("just text")
        with self.assertRaisesRegex(pm.ManifestError, "kind"):
            pm.check(self.policy, sensor=None)

    def test_depth_without_settings(self):
        with open(pm.manifest_path(self.policy), "w") as f:
            f.write("kind: depth\n")
        with self.assertRaisesRegex(pm.ManifestError, "depth"):
            pm.check(self.policy, sensor="d435_front")


if __name__ == "__main__":
    unittest.main()
