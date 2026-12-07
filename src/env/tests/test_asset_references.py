# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Every file a bundled robot asset points at must exist and be committable.

Regression test: a reorganisation dropped ``openManipulator/configuration/*.usda`` (``.gitignore`` excludes ``*.usda``,
so the move silently left them behind). A fresh clone then loaded the arm as an empty prim and env creation died with
"could not find any bodies with contact reporter API". Stdlib only, no Isaac:

    python3 -m unittest discover -s src/env/tests -p 'test_asset_references.py'
"""

import os
import re
import subprocess
import unittest

RESOURCES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "resources"))
ARM = os.path.join(RESOURCES, "openManipulator", "open_manipulator_x_static.usd")


def referenced_files(root_file: str) -> dict[str, str]:
    """{referenced file: file that references it}, following relative ``@./x@`` paths through ASCII USD layers."""
    found: dict[str, str] = {}
    queue = [root_file]
    while queue:
        layer = queue.pop()
        if not os.path.isfile(layer):
            continue
        with open(layer, "rb") as f:
            data = f.read()
        if not data.startswith(b"#usda"):
            continue
        for ref in re.findall(r"@(\.{1,2}/[^@\n]+)@", data.decode("utf-8", "replace")):
            target = os.path.normpath(os.path.join(os.path.dirname(layer), ref))
            if target not in found:
                found[target] = layer
                queue.append(target)
    return found


def is_ignored(path: str) -> bool:
    """True if git would leave this file out of a commit (ignored and not already tracked)."""
    proc = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", RESOURCES, "check-ignore", "-q", path], capture_output=True
    )
    return proc.returncode == 0


class AssetReferenceTests(unittest.TestCase):
    def test_arm_references_exist(self):
        refs = referenced_files(ARM)
        self.assertTrue(refs, f"no references found in {ARM}")
        missing = [f"{os.path.relpath(t, RESOURCES)} (needed by {os.path.basename(s)})"
                   for t, s in sorted(refs.items()) if not os.path.isfile(t)]
        self.assertEqual(missing, [], "referenced asset files are missing")

    def test_arm_and_its_references_are_not_gitignored(self):
        ignored = [os.path.relpath(p, RESOURCES) for p in [ARM, *sorted(referenced_files(ARM))] if is_ignored(p)]
        self.assertEqual(ignored, [], "a fresh clone would not get these files")


if __name__ == "__main__":
    unittest.main()
