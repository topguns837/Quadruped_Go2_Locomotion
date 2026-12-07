# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A container built from docker/Dockerfile must be able to import the training / play runner.

Regression test: nothing pinned ``tensordict`` (rsl-rl-lib only asks for a minimum), so a fresh image build picked a
release newer than the image's torch 2.7 and every train / play launch died with
``ImportError: cannot import name 'is_structseq_instance' from 'torch.utils._pytree'``.

Installing that pin must not resolve dependencies: torch pins older ``nvidia-*-cu12`` libraries than the ones the
Dockerfile deliberately installs, so a plain ``pip install`` of anything depending on torch downgrades them and leaves
the image's ``LD_PRELOAD`` pointing at files that no longer exist.

The Dockerfile tests run anywhere; the others run in the container:

    /workspace/isaaclab/_isaac_sim/python.sh -m pytest src/common/tests/test_runtime_deps.py
"""

import importlib.util
import os
import re
import unittest

DOCKERFILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "docker", "Dockerfile"))


class DockerfilePinTests(unittest.TestCase):
    def test_final_stage_pins_tensordict_for_torch_2_7(self):
        """The pin must be in the final stage, so no earlier unpinned install can win. torch 2.7 pairs with 0.8.x."""
        with open(DOCKERFILE) as f:
            lines = [line for line in f.read().split("\nFROM ")[-1].splitlines() if not line.lstrip().startswith("#")]
        commands = "\n".join(lines).replace("\\\n", " ")
        installs = [line for line in commands.splitlines() if "pip install" in line and "tensordict" in line]
        self.assertTrue(installs, "the final Dockerfile stage never pins tensordict")
        self.assertRegex(installs[-1], re.compile(r"tensordict==0\.8\.\d+"))
        command = next(c for c in re.split(r"&&|\|\||;", installs[-1]) if "tensordict==" in c)
        self.assertIn("--no-deps", command, "resolving tensordict's dependencies downgrades torch's nvidia libraries")


@unittest.skipIf("/isaac-sim/" not in os.environ.get("LD_PRELOAD", ""), "not in the Isaac Sim container")
class PreloadLibraryTests(unittest.TestCase):
    def test_every_preloaded_library_exists(self):
        missing = [p for p in re.split(r"[:\s]+", os.environ["LD_PRELOAD"]) if p and not os.path.isfile(p)]
        self.assertEqual(missing, [], "LD_PRELOAD names libraries the image does not contain")


@unittest.skipIf(importlib.util.find_spec("rsl_rl") is None, "rsl_rl is not installed (run inside the container)")
class RunnerImportTests(unittest.TestCase):
    def test_rsl_rl_runners_import(self):
        from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: F401


if __name__ == "__main__":
    unittest.main()
