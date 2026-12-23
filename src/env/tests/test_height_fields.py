# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain height-field shapes (terrains/height_fields.py) -- numpy only, runs on the host.

    python3 -m pytest src/env/tests/test_height_fields.py
"""

import importlib.util
import os
import unittest

import numpy as np
from scipy import ndimage

_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "quadruped_go2_locomotion", "terrains", "height_fields.py"
)
_spec = importlib.util.spec_from_file_location("height_fields", _PATH)
hf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hf)

SIZE, SCALE = 8.0, 0.05
N = 160
HALF = SIZE / 2
PAD_HALF = hf.PAD_HALF_M
DIFFICULTIES = (0.0, 0.5, 1.0)
SEEDS = (0, 1, 2, 3)


def make(name, difficulty, seed=0, **kwargs):
    return hf.TERRAINS[name](difficulty, SIZE, SCALE, np.random.default_rng(seed), **kwargs)


def centre_coords():
    """Cell-centre x, y (m) as (N, N) arrays; row index runs along x, column index along y."""
    c = (np.arange(N) + 0.5) * SCALE - HALF
    return np.meshgrid(c, c, indexing="ij")


def pad_mask():
    x, y = centre_coords()
    return np.maximum(np.abs(x), np.abs(y)) <= PAD_HALF


def centre_row_outward(field):
    """Heights walking out from the pad along +x at y ~ 0 (one value per cell)."""
    start = N // 2 + int(round(PAD_HALF / SCALE))
    return field[start - 1 :, N // 2]


def jumps(line):
    d = np.diff(line)
    return d[np.abs(d) > 1e-9]


class Shape(unittest.TestCase):
    def test_every_type_is_registered(self):
        self.assertEqual(
            set(hf.TERRAINS),
            {"flat", "rough_two_scale", "hills_valleys", "rough_hills_valleys", "smooth_slope", "rough_slope", "steps", "blocks_kerbs", "gaps"},
        )

    def test_shape_and_dtype(self):
        for name in hf.TERRAINS:
            for d in DIFFICULTIES:
                z = make(name, d)
                self.assertEqual(z.shape, (N, N), name)
                self.assertTrue(np.issubdtype(z.dtype, np.floating), name)
                self.assertTrue(np.all(np.isfinite(z)), name)

    def test_other_tile_sizes(self):
        z = hf.TERRAINS["steps"](0.5, 6.0, 0.1, np.random.default_rng(0))
        self.assertEqual(z.shape, (60, 60))

    def test_centre_pad_is_flat_and_at_zero(self):
        mask = pad_mask()
        for name in hf.TERRAINS:
            for d in DIFFICULTIES:
                for seed in SEEDS:
                    for kwargs in ({}, {"direction": -1}) if name in ("steps", "smooth_slope", "rough_slope") else ({},):
                        z = make(name, d, seed, **kwargs)
                        self.assertTrue(np.all(z[mask] == 0.0), f"{name} d={d} seed={seed}")

    def test_edges_are_at_zero(self):
        for name in hf.TERRAINS:
            for d in DIFFICULTIES:
                for seed in SEEDS:
                    z = make(name, d, seed)
                    for edge in (z[0], z[-1], z[:, 0], z[:, -1]):
                        self.assertTrue(np.all(edge == 0.0), f"{name} d={d} seed={seed}")

    def test_same_seed_same_tile_different_seed_different_tile(self):
        for name in ("rough_two_scale", "hills_valleys", "steps", "blocks_kerbs", "gaps"):
            np.testing.assert_array_equal(make(name, 0.7, 5), make(name, 0.7, 5))
            self.assertFalse(np.array_equal(make(name, 0.7, 5), make(name, 0.7, 6)), name)

    def test_flat_is_flat(self):
        self.assertTrue(np.all(make("flat", 1.0) == 0.0))

    def test_harder_is_not_easier(self):
        """Peak-to-peak height never falls with difficulty and rises overall (same seed, same layout)."""
        for name in hf.TERRAINS:
            if name == "flat":
                continue
            for seed in SEEDS:
                p2p = [np.ptp(make(name, d, seed)) for d in DIFFICULTIES]
                self.assertLessEqual(p2p[0], p2p[1] + 1e-9, f"{name} seed={seed} {p2p}")
                slack = 0.25 * p2p[1] if "hills" in name else 1e-9  # a late hill can sit on an earlier one's top
                self.assertLessEqual(p2p[1], p2p[2] + slack, f"{name} seed={seed} {p2p}")
                self.assertGreater(p2p[2], p2p[0], f"{name} seed={seed} {p2p}")


class Slopes(unittest.TestCase):
    def test_grade_matches_difficulty(self):
        for d in (0.25, 0.5, 1.0):
            line = centre_row_outward(make("smooth_slope", d))
            up = line[1 : int(1.2 / SCALE)]  # the first 1.2 m of the climb, from the first cell off the pad
            grade = np.polyfit(np.arange(len(up)) * SCALE, up, 1)[0]
            self.assertAlmostEqual(grade, 0.30 * d, delta=0.05 * 0.30 * d + 1e-3, msg=f"d={d}")

    def test_direction_flips_the_sign(self):
        up = make("smooth_slope", 1.0, direction=1)
        down = make("smooth_slope", 1.0, direction=-1)
        np.testing.assert_allclose(up, -down)
        self.assertGreater(up.max(), 0.4)
        self.assertLess(up.min(), 1e-12)

    def test_it_climbs_then_returns_to_zero(self):
        line = centre_row_outward(make("smooth_slope", 1.0))
        self.assertAlmostEqual(line.max(), 0.30 * 1.4, delta=0.1)  # peak about halfway out
        self.assertEqual(line[-1], 0.0)

    def test_rough_slope_is_the_slope_plus_bumps(self):
        d = 1.0
        smooth = make("smooth_slope", d)
        rough = make("rough_slope", d)
        bumps = rough - smooth * (0.25 / 0.30)
        self.assertGreater(np.ptp(bumps), 0.02)
        self.assertLess(np.ptp(bumps), 0.07)
        steepest = np.max(np.abs(np.diff(centre_row_outward(smooth)))) / SCALE
        self.assertAlmostEqual(steepest, 0.30, delta=0.02)
        self.assertLessEqual(np.max(np.abs(np.diff(centre_row_outward(make("rough_slope", 0.0))))), 1e-12)


class Steps(unittest.TestCase):
    def expected_count(self, d):
        return 1 + int(np.floor(3 * d + 0.5))

    def test_number_of_risers_and_their_height(self):
        for d in DIFFICULTIES:
            for seed in SEEDS:
                j = jumps(centre_row_outward(make("steps", d, seed)))
                n = self.expected_count(d)
                ups, downs = j[j > 0], j[j < 0]
                self.assertEqual(len(ups), n, f"d={d}")
                self.assertEqual(len(downs), n, f"d={d}")
                riser = 0.03 + 0.09 * d
                np.testing.assert_allclose(np.abs(j), riser, atol=1e-9, err_msg=f"d={d}")
                self.assertGreaterEqual(riser, 0.03 - 1e-9)
                self.assertLessEqual(riser, 0.12 + 1e-9)

    def test_risers_are_vertical(self):
        """Every riser is one cell wide: height jumps by exactly one riser or not at all."""
        for seed in SEEDS:
            z = make("steps", 1.0, seed)
            for line in (centre_row_outward(z), z[N // 2, N // 2 :], z[N // 2 :, N // 2 + 3]):
                for step in np.abs(np.diff(line)):
                    self.assertTrue(step < 1e-9 or abs(step - 0.12) < 1e-9, step)

    def test_step_depth_is_in_range(self):
        for d in DIFFICULTIES:
            for seed in SEEDS:
                line = centre_row_outward(make("steps", d, seed))
                where = np.flatnonzero(np.abs(np.diff(line)) > 1e-9)
                ups = [w for w in where if line[w + 1] > line[w]]
                step_depths = np.diff(ups) * SCALE
                for t in step_depths:
                    self.assertGreaterEqual(t, 0.25 - SCALE)
                    self.assertLessEqual(t, 0.45 + SCALE)

    def test_four_steps_still_fit_between_pad_and_edge(self):
        for seed in range(20):
            line = centre_row_outward(make("steps", 1.0, seed))
            self.assertEqual(len(jumps(line)), 8)
            self.assertEqual(line[-1], 0.0)

    def test_direction_goes_down_first(self):
        up = centre_row_outward(make("steps", 1.0, 3, direction=1))
        down = centre_row_outward(make("steps", 1.0, 3, direction=-1))
        np.testing.assert_allclose(up, -down)
        self.assertGreater(up.max(), 0.4)


ONLY_BLOCKS = {"n_kerbs": 0, "n_clusters": 0}
ONLY_KERBS = {"n_blocks": 0, "n_clusters": 0}
ONLY_CLUSTERS = {"n_blocks": 0, "n_kerbs": 0}


def components(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    return labels, count


def extent_m(labels, i):
    rows, cols = np.nonzero(labels == i)
    return (np.ptp(rows) + 1) * SCALE, (np.ptp(cols) + 1) * SCALE


class Blocks(unittest.TestCase):
    def test_everything_is_raised_and_within_the_height_range(self):
        for d in DIFFICULTIES:
            for seed in SEEDS:
                z = make("blocks_kerbs", d, seed)
                self.assertGreaterEqual(z.min(), 0.0)
                self.assertGreater(z.max(), 0.0)
                self.assertLessEqual(z.max(), 0.03 + 0.09 * d + 1e-9)
                self.assertGreaterEqual(z[z > 0].min(), 0.03 - 1e-9)

    def test_blocks_are_at_least_40_cm_wide(self):
        z = make("blocks_kerbs", 0.5, 1, **ONLY_BLOCKS)
        labels, count = components(z > 0)
        self.assertGreaterEqual(count, 3)
        for i in range(1, count + 1):
            self.assertGreaterEqual(min(extent_m(labels, i)), 0.4 - SCALE)

    def test_kerbs_are_long_and_narrow(self):
        for seed in SEEDS:
            z = make("blocks_kerbs", 1.0, seed, **ONLY_KERBS)
            labels, count = components(z > 0)
            self.assertGreaterEqual(count, 2)
            for i in range(1, count + 1):
                area = np.sum(labels == i) * SCALE**2
                length = max(extent_m(labels, i))
                self.assertGreaterEqual(length, 1.0)
                self.assertLessEqual(area / length, 0.32 + 0.1)  # width at most about 30 cm

    def test_a_post_field_is_several_small_posts_of_different_heights(self):
        z = make("blocks_kerbs", 1.0, 0, n_clusters=1, n_blocks=0, n_kerbs=0)
        labels, count = components(z > 0)
        self.assertGreaterEqual(count, 4)
        for i in range(1, count + 1):
            self.assertLessEqual(max(extent_m(labels, i)), 0.25 + 2 * SCALE)
        self.assertGreater(len(np.unique(z[z > 0])), 1)
        self.assertLessEqual(max(np.ptp(np.nonzero(z > 0)[0]), np.ptp(np.nonzero(z > 0)[1])) * SCALE, 2.0)

    def test_some_blocks_have_a_second_tier(self):
        found = 0
        for seed in range(6):
            z = make("blocks_kerbs", 1.0, seed, **ONLY_BLOCKS)
            labels, count = components(z > 0)
            found += sum(len(np.unique(z[labels == i])) > 1 for i in range(1, count + 1))
        self.assertGreater(found, 0)

    def test_the_kinds_are_kept_apart(self):
        """15 cm of bare ground between features, so each reads as its own object."""
        for seed in range(6):
            labels, count = components(make("blocks_kerbs", 1.0, seed) > 0)
            for i in range(1, count + 1):
                grown = ndimage.binary_dilation(labels == i, structure=np.ones((3, 3)), iterations=2)
                self.assertFalse(np.any(grown & (labels > 0) & (labels != i)), f"seed={seed}")

    def test_the_complex_mix_appears_by_default(self):
        z = make("blocks_kerbs", 1.0, 0)
        labels, count = components(z > 0)
        sizes = sorted(max(extent_m(labels, i)) for i in range(1, count + 1))
        self.assertGreater(count, 10)  # blocks + kerbs + posts
        self.assertGreaterEqual(sizes[-1], 1.0)  # a kerb
        self.assertLessEqual(sizes[0], 0.3)  # a post


NO_COMPLEX = {"n_bridged": 0, "n_double": 0, "n_stone_fields": 0}


class Gaps(unittest.TestCase):
    def depth_range(self, d):
        return 0.10 + 0.20 * d

    def test_nothing_is_above_ground_and_depth_follows_difficulty(self):
        for d in DIFFICULTIES:
            for seed in SEEDS:
                z = make("gaps", d, seed)
                self.assertLessEqual(z.max(), 0.0)
                self.assertAlmostEqual(z.min(), -self.depth_range(d), places=9)

    def test_walls_are_vertical(self):
        """A cell is either ground or at least the shallowest gap depth: no ramps, no shallow ledges."""
        for d in DIFFICULTIES:
            for seed in SEEDS:
                z = make("gaps", d, seed)
                self.assertTrue(np.all((z == 0.0) | (z <= -0.10 + 1e-9)), f"d={d} seed={seed}")

    def test_more_gaps_and_a_smaller_clearance_make_a_denser_field(self):
        """clearance_m + the counts decide the density; the defaults keep the old 0.40 m spacing."""
        sparse = [(make("gaps", 1.0, s) < 0).mean() for s in SEEDS]
        dense = [(make("gaps", 1.0, s, n_trenches=20, n_pits=24, clearance_m=0.25) < 0).mean() for s in SEEDS]
        self.assertGreater(np.mean(dense), 1.3 * np.mean(sparse))
        x, y = centre_coords()
        pad = np.hypot(x, y) <= hf.PAD_M / 2
        for s in SEEDS:  # the spawn pad stays flat
            z = make("gaps", 1.0, s, n_trenches=20, n_pits=24, clearance_m=0.25)
            self.assertTrue(np.all(z[pad] == 0.0))

    def test_gaps_differ_in_depth(self):
        values = np.unique(make("gaps", 1.0, 0))
        self.assertGreater(len(values), 2)

    def test_trench_width_and_length(self):
        for d in DIFFICULTIES:
            for seed in SEEDS:
                z = make("gaps", d, seed, n_trenches=1, n_pits=0, angle=0.0, **NO_COMPLEX)
                rows, cols = np.nonzero(z < 0)
                dims = sorted([(np.ptp(rows) + 1) * SCALE, (np.ptp(cols) + 1) * SCALE])
                width, length = dims
                self.assertGreaterEqual(width, 0.05 - 1e-9)
                self.assertLessEqual(width, 0.05 + 0.20 * d + SCALE, f"d={d}")
                self.assertGreaterEqual(length, 0.8 - SCALE)
                self.assertLessEqual(length, 3.0 + SCALE)

    def test_gaps_get_wider_with_difficulty(self):
        area = [np.mean(make("gaps", d, 4, n_trenches=3, n_pits=3, **NO_COMPLEX) < 0) for d in DIFFICULTIES]
        self.assertLess(area[0], area[1])
        self.assertLess(area[1], area[2])

    def test_gaps_stay_clear_of_the_pad_and_the_border(self):
        x, y = centre_coords()
        reach = np.maximum(np.abs(x), np.abs(y))
        for d in DIFFICULTIES:
            for seed in range(10):
                gap = make("gaps", d, seed) < 0
                self.assertTrue(np.all(reach[gap] >= PAD_HALF + 0.4 - SCALE), f"d={d} seed={seed}")
                self.assertTrue(np.all(reach[gap] <= HALF - 0.4 + SCALE), f"d={d} seed={seed}")

    def test_ground_between_gaps(self):
        """Dilating one gap by 35 cm never reaches another."""
        for d in DIFFICULTIES:
            for seed in range(10):
                labels, count = ndimage.label(make("gaps", d, seed) < 0, structure=np.ones((3, 3)))
                for i in range(1, count + 1):
                    grown = ndimage.binary_dilation(labels == i, structure=np.ones((3, 3)), iterations=7)
                    others = (labels > 0) & (labels != i)
                    self.assertFalse(np.any(grown & others), f"d={d} seed={seed}")

    def test_a_bridged_trench_is_two_gaps_with_a_wide_bridge_between(self):
        for seed in SEEDS:
            z = make("gaps", 1.0, seed, n_trenches=0, n_pits=0, n_bridged=1, n_double=0, n_stone_fields=0, angle=0.0)
            labels, count = components(z < 0)
            self.assertEqual(count, 2, f"seed={seed}")
            near = ndimage.binary_dilation(labels == 1, structure=np.ones((3, 3)), iterations=14)
            self.assertTrue(np.any(near & (labels == 2)))  # the bridge is 60 cm
            far = ndimage.binary_dilation(labels == 1, structure=np.ones((3, 3)), iterations=7)
            self.assertFalse(np.any(far & (labels == 2)))

    def test_a_double_trench_is_two_parallel_trenches(self):
        for seed in SEEDS:
            z = make("gaps", 1.0, seed, n_trenches=0, n_pits=0, n_bridged=0, n_double=1, n_stone_fields=0, angle=0.0)
            labels, count = components(z < 0)
            self.assertEqual(count, 2, f"seed={seed}")
            for i in (1, 2):
                self.assertGreaterEqual(max(extent_m(labels, i)), 0.8 - SCALE)
            rows1, rows2 = (np.nonzero(labels == i)[0] for i in (1, 2))
            self.assertLess(abs(rows1.mean() - rows2.mean()) * SCALE, 1.5)  # a pair, side by side

    def test_a_stone_field_is_a_moat_with_stepping_stones(self):
        for seed in SEEDS:
            z = make("gaps", 1.0, seed, n_trenches=0, n_pits=0, n_bridged=0, n_double=0, n_stone_fields=1)
            gap = z < 0
            labels, count = components(gap)
            self.assertEqual(count, 1, f"seed={seed}")
            islands, n_islands = components(ndimage.binary_fill_holes(gap) & ~gap)
            self.assertGreaterEqual(n_islands, 3, f"seed={seed}")
            for i in range(1, n_islands + 1):
                self.assertLessEqual(max(extent_m(islands, i)), 0.50 + SCALE)
                self.assertGreaterEqual(min(extent_m(islands, i)), 0.2)

    def test_complex_gaps_appear_by_default_only_when_hard_enough(self):
        def stone_islands(d):
            gap = make("gaps", d, 1) < 0
            return components(ndimage.binary_fill_holes(gap) & ~gap)[1]

        self.assertEqual(stone_islands(0.0), 0)
        self.assertGreaterEqual(stone_islands(1.0), 3)

    def test_both_trenches_and_pits_occur(self):
        labels, count = ndimage.label(make("gaps", 1.0, 0) < 0, structure=np.ones((3, 3)))
        extents = []
        for i in range(1, count + 1):
            rows, cols = np.nonzero(labels == i)
            extents.append(max(np.ptp(rows), np.ptp(cols)) * SCALE)
        self.assertTrue(any(e > 0.5 for e in extents), extents)  # a trench, at least 0.8 m long
        self.assertTrue(any(e <= 0.45 for e in extents), extents)  # a pit, at most 40 cm across


class Hills(unittest.TestCase):
    def test_local_slope_never_exceeds_the_limit(self):
        for seed in range(10):
            z = make("hills_valleys", 1.0, seed)
            slope = max(np.max(np.abs(np.diff(z, axis=0))), np.max(np.abs(np.diff(z, axis=1)))) / SCALE
            self.assertLessEqual(slope, 0.30 + 1e-9, f"seed={seed}")

    def test_hills_reach_a_useful_height(self):
        self.assertGreater(np.mean([np.ptp(make("hills_valleys", 1.0, s)) for s in range(10)]), 0.2)

    def test_both_mounds_and_dips_occur(self):
        fields = [make("hills_valleys", 1.0, s) for s in range(10)]
        self.assertGreater(np.mean([z.max() for z in fields]), 0.05)
        self.assertLess(np.mean([z.min() for z in fields]), -0.05)


def local_slopes(z):
    """Slope (rise over run) of every cell step along x and along y, flattened."""
    return np.concatenate([np.abs(np.diff(z, axis=0)).ravel(), np.abs(np.diff(z, axis=1)).ravel()]) / SCALE


class Dunes(unittest.TestCase):
    """hills_valleys is dune-like: slope that varies, several peaks and dips, peaks of different sharpness."""

    def test_slope_varies_across_the_tile(self):
        def spread(z):
            s = local_slopes(z)
            s = s[s > 0.01]
            return float(np.percentile(s, 90) / np.median(s))

        hills = np.mean([spread(make("hills_valleys", 1.0, s)) for s in range(6)])
        ramp = np.mean([spread(make("smooth_slope", 1.0, s)) for s in range(6)])
        self.assertGreater(hills, 2.0)
        self.assertGreater(hills, 1.5 * ramp)

    def test_steep_faces_and_gentle_faces_both_occur(self):
        for seed in range(4):
            s = local_slopes(make("hills_valleys", 1.0, seed))
            self.assertGreater(np.percentile(s, 99.5), 0.2, f"seed={seed}")  # some face near the limit
            self.assertLess(np.median(s[s > 0.01]), 0.15, f"seed={seed}")  # most of the ground is gentler

    def test_several_separate_peaks_and_dips(self):
        peaks, dips = [], []
        outside = ~pad_mask()
        for seed in range(6):
            z = make("hills_valleys", 1.0, seed)
            k = int(0.8 / SCALE)
            up = (z == ndimage.maximum_filter(z, size=k)) & (z > 0.04) & outside
            dn = (z == ndimage.minimum_filter(z, size=k)) & (z < -0.04) & outside
            peaks.append(int(ndimage.label(up)[1]))
            dips.append(int(ndimage.label(dn)[1]))
        self.assertGreaterEqual(np.mean(peaks), 3)
        self.assertGreaterEqual(np.mean(dips), 2)

    def test_peak_sharpness_varies(self):
        """Curvature at the tops: some peaks are rounded, some pointy, so the spread across a tile is wide."""
        ratios = []
        for seed in range(8):
            z = make("hills_valleys", 1.0, seed)
            k = int(0.8 / SCALE)
            tops = (z == ndimage.maximum_filter(z, size=k)) & (z > 0.05) & ~pad_mask()
            curv = -(
                np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1) - 4 * z
            ) / SCALE**2 / np.maximum(z, 1e-9)  # curvature relative to height
            c = curv[tops]
            if len(c) >= 2:
                ratios.append(float(np.max(c) / max(np.min(c), 1e-9)))
        self.assertGreater(np.mean(ratios), 2.0)

    def test_limiter_shaves_a_spike_but_keeps_a_dome(self):
        n = 100
        c = (np.arange(n) + 0.5) * SCALE
        x, y = np.meshgrid(c, c, indexing="ij")
        dome = 0.2 * np.exp(-((x - 1.5) ** 2 + (y - 1.5) ** 2) / (2 * 0.8**2))
        spike = 0.3 * np.exp(-np.hypot(x - 3.5, y - 3.5) / 0.05)
        z = dome + spike
        out = hf.limit_local_slope(z, 0.30, SCALE)
        self.assertLessEqual(local_slopes(out).max(), 0.30 + 1e-9)
        near_dome = (np.hypot(x - 1.5, y - 1.5) < 1.2)
        self.assertGreater(out[near_dome].sum(), 0.97 * z[near_dome].sum())  # a global scale-down would lose much more
        self.assertLess(out[np.hypot(x - 3.5, y - 3.5) < 0.1].max(), spike.max())

    def test_density_option(self):
        few = np.mean([len(np.unique(np.round(make("hills_valleys", 1.0, s, n_dunes=4), 2))) for s in range(3)])
        many = np.mean([len(np.unique(np.round(make("hills_valleys", 1.0, s, n_dunes=20), 2))) for s in range(3)])
        self.assertGreater(many, few)


class HillHeight(unittest.TestCase):
    def ptp(self, height_m, max_slope=0.3):
        return float(np.mean([np.ptp(make("hills_valleys", 1.0, s, height_m=height_m, max_slope=max_slope)) for s in range(8)]))

    def test_raising_height_raises_the_hills(self):
        a, b, c = self.ptp(0.1), self.ptp(0.2), self.ptp(0.3)
        self.assertLess(a, b)
        self.assertLess(b, c)

    def test_default_height_is_clearly_taller_than_the_old_cap(self):
        self.assertGreater(self.ptp(0.4), 0.45)  # was 0.29 m at max_slope 0.3 whatever height_m was

    def test_slope_limit_still_holds_when_tall(self):
        for seed in range(4):
            z = make("hills_valleys", 1.0, seed, height_m=0.8)
            slope = max(np.max(np.abs(np.diff(z, axis=0))), np.max(np.abs(np.diff(z, axis=1)))) / SCALE
            self.assertLessEqual(slope, 0.3 + 1e-9)

    def test_no_warning_when_widening_was_enough(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for seed in range(4):
                make("hills_valleys", 1.0, seed, height_m=0.2)
        self.assertEqual(buf.getvalue(), "")


class SpawnPad(unittest.TestCase):
    def mask(self, pad_m):
        x, y = centre_coords()
        return np.maximum(np.abs(x), np.abs(y)) <= pad_m / 2

    def test_pad_is_flat_for_every_shape_and_size(self):
        for pad_m in (1.2, 2.0, 3.0):
            mask = self.mask(pad_m)
            for name in hf.TERRAINS:
                for d in DIFFICULTIES:
                    for seed in (0, 1):
                        z = make(name, d, seed, pad_m=pad_m)
                        self.assertTrue(np.all(z[mask] == 0.0), f"{name} pad={pad_m} d={d}")
                        for edge in (z[0], z[-1], z[:, 0], z[:, -1]):
                            self.assertTrue(np.all(edge == 0.0), name)

    def test_smaller_pad_lets_features_start_closer(self):
        for name, kw in (("smooth_slope", {}), ("steps", {})):
            small = make(name, 1.0, 0, pad_m=1.2, **kw)
            big = make(name, 1.0, 0, pad_m=2.0, **kw)
            band = self.mask(2.0) & ~self.mask(1.2)
            self.assertTrue(np.any(small[band] != 0.0), name)
            self.assertTrue(np.all(big[band] == 0.0), name)

    def test_default_is_the_old_two_metre_pad(self):
        self.assertEqual(hf.PAD_M, 2.0)
        self.assertEqual(hf.PAD_HALF_M, 1.0)
        for name in ("steps", "gaps", "blocks_kerbs", "rough_slope"):
            np.testing.assert_array_equal(make(name, 0.7, 3), make(name, 0.7, 3, pad_m=2.0))

    def test_gaps_and_blocks_keep_clear_of_a_small_pad(self):
        mask = self.mask(1.2)
        grown = ndimage.binary_dilation(mask, iterations=int(0.2 / SCALE))
        for seed in range(4):
            self.assertTrue(np.all(make("gaps", 1.0, seed, pad_m=1.2)[grown] == 0.0))
            self.assertTrue(np.all(make("blocks_kerbs", 1.0, seed, pad_m=1.2)[grown] == 0.0))


class RoughHills(unittest.TestCase):
    def fine(self, z):
        """Cell-to-cell height change, the part the smooth hills do not have."""
        return float(np.mean(np.abs(np.diff(z, axis=0))))

    def test_bumps_add_fine_roughness_the_smooth_hills_lack(self):
        for seed in SEEDS:
            smooth, rough = make("hills_valleys", 1.0, seed), make("rough_hills_valleys", 1.0, seed)
            self.assertGreater(self.fine(rough), 1.3 * self.fine(smooth), f"seed={seed}")

    def test_bumps_zero_is_the_smooth_hills_exactly(self):
        for seed in SEEDS:
            np.testing.assert_array_equal(
                make("rough_hills_valleys", 0.7, seed, bumps_m=0.0), make("hills_valleys", 0.7, seed)
            )

    def test_the_hills_underneath_are_the_same_layout(self):
        smooth = make("hills_valleys", 1.0, 2)
        rough = make("rough_hills_valleys", 1.0, 2)
        blurred = ndimage.uniform_filter(rough - smooth, size=int(0.5 / SCALE))
        self.assertLess(np.max(np.abs(blurred)), 0.02)  # only the bumps differ; their local mean is about zero

    def test_the_slope_limit_holds_for_the_hills_underneath(self):
        for seed in range(6):
            z = make("rough_hills_valleys", 1.0, seed)
            hills = ndimage.uniform_filter(z, size=int(0.4 / SCALE))  # the bumps average out, the hills stay
            slope = max(np.max(np.abs(np.diff(hills, axis=0))), np.max(np.abs(np.diff(hills, axis=1)))) / SCALE
            self.assertLessEqual(slope, 0.30 + 0.10, f"seed={seed}")  # bumps do not average out completely

    def test_bump_size_follows_the_argument(self):
        small = np.ptp(make("rough_hills_valleys", 1.0, 0, bumps_m=0.02) - make("hills_valleys", 1.0, 0))
        large = np.ptp(make("rough_hills_valleys", 1.0, 0, bumps_m=0.08) - make("hills_valleys", 1.0, 0))
        self.assertGreater(large, 2 * small)


class Rough(unittest.TestCase):
    def test_two_scales_of_roughness(self):
        z = make("rough_two_scale", 1.0, 0)
        self.assertGreater(np.ptp(z), 0.12)
        self.assertLess(np.ptp(z), 0.30)
        fine = z - ndimage.uniform_filter(z, size=int(0.8 / SCALE))
        self.assertGreater(np.std(fine), 0.003)

    def test_difficulty_zero_is_flat(self):
        self.assertTrue(np.all(make("rough_two_scale", 0.0) == 0.0))


class Helpers(unittest.TestCase):
    def test_value_noise_is_smooth_and_bounded(self):
        v = hf.value_noise(N, 16, np.random.default_rng(0))
        self.assertEqual(v.shape, (N, N))
        self.assertLessEqual(np.max(np.abs(v)), 1.0)
        self.assertLess(np.max(np.abs(np.diff(v, axis=0))), 0.25)

    def test_clamp_local_slope_only_scales_when_needed(self):
        steep = np.zeros((10, 10))
        steep[5:] = 1.0
        out = hf.clamp_local_slope(steep, 0.3, 0.05)
        self.assertAlmostEqual(np.max(np.abs(np.diff(out, axis=0))) / 0.05, 0.3)
        gentle = np.linspace(0, 0.1, 10)[:, None] * np.ones((1, 10))
        np.testing.assert_array_equal(hf.clamp_local_slope(gentle, 0.3, 0.05), gentle)


if __name__ == "__main__":
    unittest.main()
