# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manual command mode must work before the first command arrives.

Regression test: ``play.py --manual_commands`` crashed on its first step ("size of tensor (6) must match ... (5)")
whenever the slider had not written its file yet, because the default manual command was still 5 wide after height
became the 6th command.

Needs torch only: the Isaac Lab imports of mdp/commands.py are replaced by stand-ins. Run in the container:

    /workspace/isaaclab/_isaac_sim/python.sh -m pytest src/env/tests/test_manual_command.py
"""

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

MDP = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp")
NOMINAL_HEIGHT = 0.337


class _ParentCommand:
    """Stand-in for Isaac Lab's UniformVelocityCommand: only what the subclass relies on."""

    def __init__(self, cfg, env):
        self.cfg, self.num_envs, self.device, self.metrics = cfg, 3, "cpu", {}
        self.vel_command_b = torch.zeros(self.num_envs, 3)


def _load_commands_module():
    """Load mdp/commands.py by path with its Isaac Lab imports stubbed; sys.modules is restored afterwards."""
    stubs = {name: mock.MagicMock() for name in (
        "isaaclab", "isaaclab.utils", "isaaclab.utils.math", "isaaclab.markers", "isaaclab.markers.config",
        "isaaclab.envs", "isaaclab.envs.mdp", "isaaclab.envs.mdp.commands",
        "isaaclab.envs.mdp.commands.velocity_command", "isaaclab.envs.mdp.commands.commands_cfg",
    )}
    stubs["isaaclab.utils"].configclass = lambda cls: cls
    stubs["isaaclab.envs.mdp.commands.velocity_command"].UniformVelocityCommand = _ParentCommand
    stubs["isaaclab.envs.mdp.commands.commands_cfg"].UniformVelocityCommandCfg = object
    package = types.ModuleType("_mdp_under_test")
    package.__path__ = [MDP]
    stubs["_mdp_under_test"] = package
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_mdp_under_test.commands", os.path.join(MDP, "commands.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None or not hasattr(torch, "nn"), "torch not available on this interpreter")
class ManualCommandTests(unittest.TestCase):
    def setUp(self):
        module = _load_commands_module()
        cfg = types.SimpleNamespace(nominal_height=NOMINAL_HEIGHT)
        self.term = module.UniformVelocityCommandWithPitch(cfg, env=None)

    def test_step_before_the_first_manual_command_stands_at_nominal_height(self):
        self.term.enable_manual_override()
        self.term._update_command()
        expected = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, NOMINAL_HEIGHT]).repeat(3, 1)
        torch.testing.assert_close(self.term.command, expected)

    def test_five_and_six_value_commands_apply(self):
        self.term.enable_manual_override()
        for values, height in (([0.1, 0.0, 0.0, 0.0, 0.0], NOMINAL_HEIGHT), ([0.1, 0.0, 0.0, 0.0, 0.0, 0.30], 0.30)):
            self.term.set_manual_command(values)
            self.term._update_command()
            self.assertAlmostEqual(self.term.command[0, 5].item(), height, places=5)
            self.assertAlmostEqual(self.term.command[0, 0].item(), 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
