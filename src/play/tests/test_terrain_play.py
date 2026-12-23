# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``--terrain`` of play.py: which grid columns a name means and which tiles N robots get (terrain_play.py, no Isaac Sim)."""

import os
import sys
import unittest
from collections import namedtuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

import terrain_play as tp  # noqa: E402

Column = namedtuple("Column", "shape variant")
MIX = [
    Column("flat", ""),
    Column("rough_two_scale", ""),
    Column("smooth_slope", "up"),
    Column("smooth_slope", "down"),
    Column("steps", "up"),
    Column("steps", "down"),
    Column("gaps", ""),
]


class ResolveTerrain(unittest.TestCase):
    def test_a_bare_shape_means_all_its_variants(self):
        self.assertEqual(tp.resolve_terrain("steps", MIX), [4, 5])
        self.assertEqual(tp.resolve_terrain("smooth_slope", MIX), [2, 3])

    def test_an_exact_label_picks_one_column(self):
        self.assertEqual(tp.resolve_terrain("steps_up", MIX), [4])
        self.assertEqual(tp.resolve_terrain("gaps", MIX), [6])

    def test_a_shape_with_an_underscore_is_not_mistaken_for_a_variant(self):
        self.assertEqual(tp.resolve_terrain("rough_two_scale", MIX), [1])
        with self.assertRaises(ValueError):
            tp.resolve_terrain("rough", MIX)  # a prefix of rough_two_scale, not a name

    def test_an_unknown_name_lists_the_valid_ones(self):
        with self.assertRaises(ValueError) as caught:
            tp.resolve_terrain("stairs", MIX)
        message = str(caught.exception)
        self.assertIn("stairs", message)
        for name in ("flat", "gaps", "steps", "steps_up", "smooth_slope_down"):
            self.assertIn(name, message)

    def test_names_are_trimmed(self):
        self.assertEqual(tp.resolve_terrain("  gaps ", MIX), [6])

    def test_available_names_has_labels_and_bare_shapes_once(self):
        names = tp.available_names(MIX)
        self.assertEqual(names, sorted(set(names)))
        self.assertIn("steps", names)
        self.assertIn("steps_down", names)
        self.assertNotIn("rough", names)


class ColumnLabels(unittest.TestCase):
    def test_variant_columns_get_a_suffix(self):
        class Mix:
            columns = MIX

        self.assertEqual(
            tp.column_labels(Mix),
            ["flat", "rough_two_scale", "smooth_slope_up", "smooth_slope_down", "steps_up", "steps_down", "gaps"],
        )


class SpreadAssignment(unittest.TestCase):
    def test_few_robots_still_span_the_difficulty_range(self):
        levels, types = tp.spread_assignment([6], list(range(10)), 4)
        self.assertEqual(levels, [0, 3, 6, 9])
        self.assertEqual(types, [6, 6, 6, 6])

    def test_one_robot_gets_the_easiest_tile(self):
        self.assertEqual(tp.spread_assignment([6], list(range(10)), 1), ([0], [6]))

    def test_more_robots_than_tiles_repeat_the_tiles_in_turn(self):
        levels, types = tp.spread_assignment([4, 5], [0, 9], 6)
        self.assertEqual(list(zip(levels, types)), [(0, 4), (9, 4), (0, 5), (9, 5), (0, 4), (9, 4)])

    def test_a_pinned_row_puts_everyone_on_it(self):
        levels, types = tp.spread_assignment([4, 5], [7], 5)
        self.assertEqual(levels, [7] * 5)
        self.assertEqual(set(types), {4, 5})

    def test_nothing_to_place_is_an_error(self):
        with self.assertRaises(ValueError):
            tp.spread_assignment([], [0], 3)
        with self.assertRaises(ValueError):
            tp.spread_assignment([1], [0], 0)


if __name__ == "__main__":
    unittest.main()
