# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cached contact-sensor body lookups (mdp/sensor_names.py) -- pure python, runs on any interpreter."""

import importlib.util
import os
import unittest

_PATH = os.path.join(os.path.dirname(__file__), "..", "quadruped_go2_locomotion", "mdp", "sensor_names.py")
_spec = importlib.util.spec_from_file_location("sensor_names", _PATH)
sn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sn)


class FakeSensor:
    """Counts how often the slow `body_names` property (a PhysX view query, ~30 ms) is read."""

    def __init__(self):
        self.reads = 0
        self._names = ["base", "FL_foot", "FR_foot", "RL_foot", "RR_foot"]

    @property
    def body_names(self):
        self.reads += 1
        return list(self._names)

    def find_bodies(self, names, preserve_order=False):
        idx = [self.body_names.index(n) for n in names]
        return idx, list(names)


class CachedSensorNamesTests(unittest.TestCase):
    def test_body_names_are_read_from_the_sensor_only_once(self):
        s = FakeSensor()
        for _ in range(10):
            self.assertEqual(sn.body_names(s)[1], "FL_foot")
        self.assertEqual(s.reads, 1)

    def test_find_bodies_is_read_only_once_per_name_list(self):
        s = FakeSensor()
        feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        idx, names = sn.find_bodies(s, feet)
        after_first = s.reads
        for _ in range(10):
            idx, names = sn.find_bodies(s, feet)
            self.assertEqual(idx, [1, 2, 3, 4])
            self.assertEqual(names, feet)
        self.assertEqual(s.reads, after_first)

    def test_different_name_lists_do_not_collide(self):
        s = FakeSensor()
        self.assertEqual(sn.find_bodies(s, ["FL_foot"])[0], [1])
        self.assertEqual(sn.find_bodies(s, ["RR_foot"])[0], [4])

    def test_each_sensor_has_its_own_cache(self):
        a, b = FakeSensor(), FakeSensor()
        b._names = ["x", "y"]
        self.assertEqual(sn.body_names(a)[0], "base")
        self.assertEqual(sn.body_names(b)[0], "x")

    def test_returned_lists_cannot_corrupt_the_cache(self):
        s = FakeSensor()
        sn.body_names(s).append("junk")
        sn.find_bodies(s, ["FL_foot"])[0].append(99)
        self.assertEqual(len(sn.body_names(s)), 5)
        self.assertEqual(sn.find_bodies(s, ["FL_foot"])[0], [1])


if __name__ == "__main__":
    unittest.main()
