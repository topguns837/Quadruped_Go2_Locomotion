# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deploy and sim2sim refuse to load a policy whose policy_manifest.yaml does not fit their camera configuration."""

import os
import sys
import tempfile
import unittest
from unittest import mock

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SRC, "deploy"))
sys.path.insert(0, os.path.join(SRC, "common"))
import policy_manifest as pm  # noqa: E402
import sensor_config as sc  # noqa: E402

try:
    import deploy_real as dr
except Exception:  # pragma: no cover - environment without the deploy deps
    dr = None


class _Base:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.policy = os.path.join(tmp.name, "policy.pt")

    def config(self, **extra) -> str:
        with open(os.path.join(SRC, "deploy", "profiles", "go2_locomotion.yaml")) as f:
            raw = yaml.safe_load(f)
        raw.update(policy_path=self.policy, **extra)
        path = os.path.join(self.dir, "profile.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(raw, f)
        return path

    def depth_manifest(self, **mount):
        settings = sc.load_sensor("d435_front")
        settings["mount"].update(mount)
        pm.write(self.policy, checkpoint="m.pt", depth=settings, git_commit=None)

    def test_blind_export_without_a_manifest_loads(self):
        self.load(self.config())

    def test_blind_manifest_loads(self):
        pm.write(self.policy, checkpoint="m.pt", depth=None, git_commit=None)
        self.load(self.config())

    def test_depth_policy_in_a_blind_profile_is_refused(self):
        self.depth_manifest()
        with self.assertRaisesRegex(pm.ManifestError, "needs a camera"):
            self.load(self.config())

    def test_depth_policy_with_its_camera_loads(self):
        self.depth_manifest()
        self.load(self.config(sensor="d435_front"))

    def test_depth_policy_with_another_camera_pose_is_refused(self):
        self.depth_manifest(pitch_deg=30.0)
        with self.assertRaisesRegex(pm.ManifestError, "mount.pitch_deg"):
            self.load(self.config(sensor="d435_front"))


@unittest.skipIf(dr is None, "deploy_real not importable here")
class DeployLoadConfig(_Base, unittest.TestCase):
    def load(self, path):
        return dr.load_config(path, "lo")

    def test_a_blind_policy_without_a_manifest_does_not_import_the_checker(self):
        """The robot's existing path must not gain a dependency on src/common."""
        with mock.patch.dict(sys.modules, {"policy_manifest": None}):
            self.load(self.config())


@unittest.skipIf(dr is None, "deploy_real not importable here")
class Sim2simLoadConfig(_Base, unittest.TestCase):
    def load(self, path):
        sys.path.insert(0, os.path.join(SRC, "sim2sim"))
        try:
            import sim2sim_mujoco
        except ImportError as e:  # pragma: no cover
            self.skipTest(f"sim2sim_mujoco not importable here: {e}")
        return sim2sim_mujoco.load_sim_config(path, None)


if __name__ == "__main__":
    unittest.main()
