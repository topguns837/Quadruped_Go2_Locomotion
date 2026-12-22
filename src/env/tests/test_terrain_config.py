# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""terrains/terrain.yaml and its loader (terrains/terrain_config.py) -- pure python + numpy, runs on the host.

    python3 -m pytest src/env/tests/test_terrain_config.py
"""

import copy
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np
import yaml

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quadruped_go2_locomotion", "terrains")
_spec = importlib.util.spec_from_file_location("terrain_config", os.path.join(_DIR, "terrain_config.py"))
tc = importlib.util.module_from_spec(_spec)
sys.modules["terrain_config"] = tc  # dataclasses look their module up here
_spec.loader.exec_module(tc)
DEFAULT = os.path.join(_DIR, "terrain.yaml")


def base(**types):
    """A small valid config: 10 columns, whatever ``types`` says."""
    return {
        "tile": {"size_m": 8.0, "resolution_m": 0.05, "rows": 10, "columns": 10},
        "curriculum": {"flat_share_floor": 0.0},
        "types": types,
    }


def counts(mix):
    out = {}
    for c in mix.columns:
        out[c.shape] = out.get(c.shape, 0) + 1
    return out


class DefaultFile(unittest.TestCase):
    def setUp(self):
        self.mix = tc.load(DEFAULT)

    def test_grid_size(self):
        self.assertEqual(self.mix.rows, 10)
        self.assertEqual(len(self.mix.columns), 20)
        self.assertEqual((self.mix.size_m, self.mix.resolution_m), (8.0, 0.05))

    def test_the_agreed_mix(self):
        self.assertEqual(
            counts(self.mix),
            {
                "flat": 3,
                "rough_two_scale": 3,
                "hills_valleys": 1,
                "rough_hills_valleys": 1,
                "smooth_slope": 2,
                "rough_slope": 3,
                "steps": 4,
                "blocks_kerbs": 1,
                "gaps": 2,
            },
        )

    def test_slopes_and_steps_are_half_up_and_half_down(self):
        for shape in ("smooth_slope", "steps"):
            directions = [c.kwargs["direction"] for c in self.mix.columns if c.shape == shape]
            self.assertEqual(sorted(directions), sorted([1, -1] * (len(directions) // 2)))

    def test_every_column_names_a_real_shape(self):
        for c in self.mix.columns:
            self.assertIn(c.shape, tc.hf.TERRAINS)

    def test_it_can_build_a_tile_from_every_column(self):
        for c in self.mix.columns:
            z = tc.make_tile(c, 0.5, size_m=7.95, resolution_m=0.05, rng=np.random.default_rng(0))
            self.assertEqual(z.shape, (159, 159))


class ShippedFiles(unittest.TestCase):
    """Every terrain file in terrains/ loads, and the files that profiles link to the phases of one run share one tile grid."""

    def test_every_file_loads(self):
        for name in sorted(os.listdir(_DIR)):
            if name.endswith(".yaml"):
                with self.subTest(name):
                    tc.load(os.path.join(_DIR, name))

    def test_the_phase_files_of_the_iter4_rough_profiles_share_a_grid(self):
        grids = []
        for name in ("rough_terrain_phase_1.yaml", "terrain.yaml"):
            mix = tc.load(os.path.join(_DIR, name))
            grids.append((mix.size_m, mix.resolution_m, mix.rows, len(mix.columns)))
        self.assertEqual(grids[0], grids[1])


class Columns(unittest.TestCase):
    def test_weights_are_shares_not_counts(self):
        mix = tc.load(base(flat={"weight": 4}, gaps={"weight": 1}))
        self.assertEqual(counts(mix), {"flat": 8, "gaps": 2})

    def test_scaling_all_weights_changes_nothing(self):
        a = tc.load(base(flat={"weight": 4}, gaps={"weight": 1}))
        b = tc.load(base(flat={"weight": 40}, gaps={"weight": 10}))
        self.assertEqual([c.shape for c in a.columns], [c.shape for c in b.columns])

    def test_largest_remainder_fills_every_column(self):
        mix = tc.load(base(flat={"weight": 1}, steps={"weight": 1}, gaps={"weight": 1}))
        self.assertEqual(sum(counts(mix).values()), 10)
        self.assertEqual(sorted(counts(mix).values()), [3, 3, 4])

    def test_disabled_types_get_no_columns(self):
        mix = tc.load(base(flat={"weight": 1}, steps={"weight": 5, "enabled": False}))
        self.assertEqual(counts(mix), {"flat": 10})

    def test_columns_follow_the_file_order(self):
        mix = tc.load(base(steps={"weight": 1}, flat={"weight": 1}))
        self.assertEqual([c.shape for c in mix.columns], ["steps"] * 5 + ["flat"] * 5)

    def test_variants_split_a_types_columns(self):
        variants = {"up": {"direction": 1}, "down": {"direction": -1}}
        mix = tc.load(base(steps={"weight": 1, "variants": variants}))
        self.assertEqual([c.kwargs["direction"] for c in mix.columns], [1] * 5 + [-1] * 5)
        self.assertEqual([c.variant for c in mix.columns][:1], ["up"])

    def test_an_odd_split_gives_the_first_variant_the_extra_column(self):
        variants = {"up": {"direction": 1}, "down": {"direction": -1}}
        mix = tc.load(base(steps={"weight": 3, "variants": variants}, flat={"weight": 7}))
        steps = [c.kwargs["direction"] for c in mix.columns if c.shape == "steps"]
        self.assertEqual(steps, [1, 1, -1])

    def test_params_reach_the_shape(self):
        mix = tc.load(base(smooth_slope={"weight": 1, "params": {"max_grade": 0.1}}))
        self.assertEqual(mix.columns[0].kwargs["max_grade"], 0.1)
        z = tc.make_tile(mix.columns[0], 1.0, 7.95, 0.05, np.random.default_rng(0))
        self.assertAlmostEqual(np.max(np.abs(np.diff(z, axis=0))) / 0.05, 0.1, delta=0.01)

    def test_difficulty_slice_remaps_the_scale(self):
        mix = tc.load(base(steps={"weight": 1, "difficulty": [0.2, 0.6]}))
        col = mix.columns[0]
        self.assertAlmostEqual(col.difficulty_at(0.0), 0.2)
        self.assertAlmostEqual(col.difficulty_at(1.0), 0.6)
        self.assertAlmostEqual(col.difficulty_at(0.5), 0.4)

    def test_a_capped_type_is_easier_than_an_uncapped_one(self):
        capped = tc.load(base(steps={"weight": 1, "difficulty": [0.0, 0.3]})).columns[0]
        free = tc.load(base(steps={"weight": 1})).columns[0]
        z_capped = tc.make_tile(capped, 1.0, 7.95, 0.05, np.random.default_rng(0))
        z_free = tc.make_tile(free, 1.0, 7.95, 0.05, np.random.default_rng(0))
        self.assertLess(np.ptp(z_capped), np.ptp(z_free))


class Validation(unittest.TestCase):
    def assert_rejected(self, cfg, text):
        with self.assertRaises(ValueError) as caught:
            tc.load(cfg)
        self.assertIn(text, str(caught.exception))

    def test_unknown_type(self):
        self.assert_rejected(base(lava={"weight": 1}), "lava")

    def test_unknown_param(self):
        self.assert_rejected(base(steps={"weight": 1, "params": {"stair_count": 9}}), "stair_count")

    def test_unknown_key_in_a_type(self):
        self.assert_rejected(base(steps={"weight": 1, "weigth_typo": 2}), "weigth_typo")

    def test_unknown_top_level_key(self):
        cfg = base(flat={"weight": 1})
        cfg["tiles"] = {}
        self.assert_rejected(cfg, "tiles")

    def test_nothing_enabled(self):
        self.assert_rejected(base(flat={"weight": 1, "enabled": False}), "enabled")

    def test_all_weights_zero(self):
        self.assert_rejected(base(flat={"weight": 0}), "weight")

    def test_negative_weight(self):
        self.assert_rejected(base(flat={"weight": -1}, steps={"weight": 2}), "weight")

    def test_bad_difficulty_slice(self):
        for bad in ([0.6, 0.2], [-0.1, 0.5], [0.0, 1.5], [0.5]):
            self.assert_rejected(base(steps={"weight": 1, "difficulty": bad}), "difficulty")

    def test_flat_share_floor(self):
        cfg = base(flat={"weight": 1}, steps={"weight": 9})
        cfg["curriculum"]["flat_share_floor"] = 0.2
        self.assert_rejected(cfg, "flat")
        cfg["curriculum"]["flat_share_floor"] = 0.1
        tc.load(cfg)

    def test_level_curriculum_keys(self):
        cfg = base(flat={"weight": 1})
        mix = tc.load(cfg)
        self.assertTrue(mix.level_curriculum)
        self.assertEqual(mix.start_row, 3)
        cfg["curriculum"].update(enabled=False, start_row=0)
        mix = tc.load(cfg)
        self.assertFalse(mix.level_curriculum)
        self.assertEqual(mix.start_row, 0)
        for bad in ({"start_row": 10}, {"start_row": -1}, {"start_row": 1.5}, {"start_row": True}, {"enabled": "yes"}):
            cfg = base(flat={"weight": 1})
            cfg["curriculum"].update(bad)
            self.assert_rejected(cfg, "curriculum")

    def test_the_shipped_file_enables_the_curriculum(self):
        mix = tc.load(tc.DEFAULT_PATH)
        self.assertTrue(mix.level_curriculum)
        self.assertLess(mix.start_row, mix.rows)

    def test_variant_params_are_checked_too(self):
        self.assert_rejected(base(steps={"weight": 1, "variants": {"a": {"nope": 1}}}), "nope")

    def test_variant_names_must_be_unique_columns_must_cover_them(self):
        variants = {"a": {"direction": 1}, "b": {"direction": -1}}
        cfg = base(steps={"weight": 1, "variants": variants})
        cfg["tile"]["columns"] = 1
        self.assert_rejected(cfg, "variant")


class SpawnPad(unittest.TestCase):
    def test_default_pad_is_the_shape_default_and_the_shipped_file_sets_one(self):
        self.assertEqual(tc.load(base(flat={"weight": 1})).pad_m, tc.hf.PAD_M)
        self.assertEqual(tc.load(DEFAULT).pad_m, 1.2)

    def test_pad_reaches_the_tile(self):
        cfg = base(steps={"weight": 1})
        cfg["tile"]["pad_m"] = 1.2
        mix = tc.load(cfg)
        z = tc.make_tile(mix.columns[0], 1.0, 7.95, 0.05, np.random.default_rng(0), pad_m=mix.pad_m)
        n = z.shape[0]
        c = (np.arange(n) + 0.5) * 0.05 - n * 0.05 / 2
        x, y = np.meshgrid(c, c, indexing="ij")
        band = (np.maximum(np.abs(x), np.abs(y)) > 0.6) & (np.maximum(np.abs(x), np.abs(y)) <= 1.0)
        self.assertTrue(np.any(z[band] != 0.0))
        self.assertTrue(np.all(z[np.maximum(np.abs(x), np.abs(y)) <= 0.6] == 0.0))

    def test_pad_limits(self):
        for bad in (0.5, 0.99, 3.6, "wide"):
            cfg = base(flat={"weight": 1})
            cfg["tile"]["pad_m"] = bad
            with self.assertRaises(ValueError, msg=str(bad)):
                tc.load(cfg)

    def test_pad_is_not_a_per_type_param(self):
        with self.assertRaises(ValueError):
            tc.load(base(steps={"weight": 1, "params": {"pad_m": 1.0}}))

    def test_summary_mentions_the_pad(self):
        self.assertIn("1.2 m pad", tc.summary(tc.load(DEFAULT)))


class Reporting(unittest.TestCase):
    def test_summary_states_the_mix(self):
        text = tc.summary(tc.load(DEFAULT))
        for name in ("flat", "steps", "gaps", "blocks_kerbs"):
            self.assertIn(name, text)
        self.assertIn("20 columns", text)
        self.assertIn("20%", text)  # steps

    def test_resolved_config_round_trips_through_a_file(self):
        mix = tc.load(DEFAULT)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "terrain.yaml")
            tc.dump(mix, path)
            again = tc.load(path)
        self.assertEqual([(c.shape, c.variant, c.kwargs, c.difficulty) for c in mix.columns],
                         [(c.shape, c.variant, c.kwargs, c.difficulty) for c in again.columns])

    def test_the_default_file_is_valid_yaml_with_the_documented_keys(self):
        with open(DEFAULT) as f:
            raw = yaml.safe_load(f)
        self.assertEqual(set(raw), {"tile", "curriculum", "types"})
        self.assertEqual(set(raw["tile"]), {"size_m", "resolution_m", "rows", "columns", "pad_m"})
        self.assertEqual(copy.deepcopy(raw["tile"])["rows"], 10)


class Quantising(unittest.TestCase):
    def test_heights_become_whole_vertical_steps(self):
        z = np.array([[0.0, 0.0151], [-0.1, 0.12]])
        q = tc.to_vertical_units(z, 0.005)
        self.assertEqual(q.dtype, np.int16)
        np.testing.assert_array_equal(q, [[0, 3], [-20, 24]])


if __name__ == "__main__":
    unittest.main()
