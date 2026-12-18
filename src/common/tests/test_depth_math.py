# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The shared stereo-depth maths (src/common/depth_math.py): disparity, axial noise, quantization, holes, range.

numpy only, so it runs on any interpreter:  python3 -m pytest src/common/tests/test_depth_math.py
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depth_math as dm  # noqa: E402

FX = 446.8
B = 0.05


class DisparityTests(unittest.TestCase):
    def test_disparity_is_fx_baseline_over_depth(self):
        z = np.array([[0.5, 1.0, 2.0]])
        np.testing.assert_allclose(dm.disparity_from_depth(z, FX, B), FX * B / z)

    def test_round_trip_is_identity_on_valid_pixels(self):
        z = np.random.default_rng(0).uniform(0.3, 2.0, (6, 9))
        np.testing.assert_allclose(dm.depth_from_disparity(dm.disparity_from_depth(z, FX, B), FX, B), z, rtol=1e-9)

    def test_invalid_pixels_stay_invalid(self):
        z = np.array([[0.0, np.nan, np.inf, -1.0, 1.0]])
        d = dm.disparity_from_depth(z, FX, B)
        np.testing.assert_array_equal(d[0, :4], 0.0)
        np.testing.assert_array_equal(dm.depth_from_disparity(d, FX, B)[0, :4], dm.INVALID)

    def test_is_valid(self):
        z = np.array([0.0, np.nan, np.inf, -1.0, 0.3])
        np.testing.assert_array_equal(dm.is_valid(z), [False, False, False, False, True])


class AxialSigmaTests(unittest.TestCase):
    def test_formula(self):
        z = np.array([0.5, 1.0, 2.0])
        np.testing.assert_allclose(dm.axial_sigma(z, 0.08, FX, B), 0.08 * z**2 / (FX * B))

    def test_the_shipped_values_give_millimetres_near_and_centimetres_far(self):
        self.assertAlmostEqual(float(dm.axial_sigma(1.0, 0.08, FX, B)), 0.0036, delta=0.0003)  # ~4 mm at 1 m
        self.assertAlmostEqual(float(dm.axial_sigma(2.0, 0.08, FX, B)), 0.0143, delta=0.001)  # ~14 mm at 2 m

    def test_grows_with_the_square_of_distance(self):
        near, far = dm.axial_sigma(np.array([0.5, 1.0]), 0.08, FX, B)
        self.assertAlmostEqual(far / near, 4.0)


class QuantizeTests(unittest.TestCase):
    def test_steps_per_pixel(self):
        d = np.array([10.00, 10.03, 10.07, 10.13])
        np.testing.assert_allclose(dm.quantize_disparity(d, 8), [10.0, 10.0, 10.125, 10.125])

    def test_quantized_depth_takes_only_discrete_levels(self):
        z = np.linspace(1.0, 1.1, 500)
        d = dm.quantize_disparity(dm.disparity_from_depth(z, FX, B), 8)
        levels = np.unique(np.round(dm.depth_from_disparity(d, FX, B), 9))
        span_px = float(dm.disparity_from_depth(np.array(1.0), FX, B) - dm.disparity_from_depth(np.array(1.1), FX, B))
        self.assertLessEqual(abs(len(levels) - span_px * 8), 3)  # one level per 1/8 px of disparity, not one per pixel
        self.assertLess(len(levels), 500)

    def test_idempotent(self):
        d = np.random.default_rng(1).uniform(5, 40, 100)
        q = dm.quantize_disparity(d, 8)
        np.testing.assert_allclose(dm.quantize_disparity(q, 8), q)

    def test_rejects_non_positive_steps(self):
        with self.assertRaises(ValueError):
            dm.quantize_disparity(np.array([1.0]), 0)


class RangeTests(unittest.TestCase):
    def test_outside_the_range_is_no_reading(self):
        z = np.array([0.1, 0.28, 1.0, 2.0, 2.5])
        np.testing.assert_array_equal(dm.clip_range(z, 0.28, 2.0), [0.0, 0.28, 1.0, 2.0, 0.0])

    def test_does_not_modify_the_input(self):
        z = np.array([0.1, 1.0])
        dm.clip_range(z, 0.28, 2.0)
        np.testing.assert_array_equal(z, [0.1, 1.0])


class OcclusionShadowTests(unittest.TestCase):
    """A near surface hides the background from the right imager, so the far pixels just LEFT of the near surface's left edge
    get no reading; the band is as wide as the disparity jump."""

    FX, B = 100.0, 0.05  # disparity = 5 / z pixels

    def step(self, near=1.0, far=2.0, edge=4, width=10):
        z = np.full((6, width), far)
        z[:, edge:] = near  # a near object on the right, far wall on the left: a vertical edge between edge-1 and edge
        return z

    def mask(self, z, cap=30, **kw):
        return dm.occlusion_shadow_mask(z, self.FX, self.B, cap, **kw)

    def test_the_band_is_the_disparity_jump_wide_and_on_the_far_side(self):
        m = self.mask(self.step())  # disparity 5 vs 2.5: a 2.5 px jump -> 3 columns
        self.assertTrue(m[:, 1:4].all())
        self.assertFalse(m[:, :1].any() or m[:, 4:].any())  # the near object itself and the far wall further left are fine

    def test_a_bigger_jump_casts_a_wider_shadow(self):
        narrow = self.mask(self.step(near=1.0, far=2.0), cap=30).sum(axis=1)[0]
        wide = self.mask(self.step(near=0.5, far=2.0, edge=12, width=16), cap=30).sum(axis=1)[0]  # 10 vs 2.5 px: 8 columns
        self.assertEqual(int(narrow), 3)
        self.assertEqual(int(wide), 8)

    def test_the_band_is_capped(self):
        m = self.mask(self.step(near=0.5, far=2.0, edge=12, width=16), cap=4)
        self.assertEqual(int(m[0].sum()), 4)

    def test_cap_zero_turns_it_off(self):
        self.assertFalse(self.mask(self.step(), cap=0).any())

    def test_a_near_surface_on_the_left_casts_no_shadow(self):
        """The right imager sits to the right, so a near object only hides the background to its left."""
        z = np.full((6, 10), 2.0)
        z[:, :4] = 1.0
        self.assertFalse(self.mask(z).any())

    def test_a_small_jump_is_not_an_edge(self):
        z = self.step(near=1.9, far=2.0)  # 0.13 px of disparity
        self.assertFalse(self.mask(z).any())

    def test_a_floor_ramp_casts_no_shadow(self):
        rows = np.linspace(0.4, 2.0, 60)[:, None] * np.ones((1, 106))
        self.assertFalse(dm.occlusion_shadow_mask(rows, 106 * 240.0 / 480, 0.049968, 30).any())

    def test_pixels_without_a_reading_are_neither_edges_nor_marked(self):
        z = self.step()
        z[:, 3] = 0.0  # a hole right at the edge: nothing to compare with, nothing to mark
        m = self.mask(z)
        self.assertFalse(m[:, 3].any())
        self.assertFalse(m[:, 4:].any())

    def test_only_the_background_is_marked(self):
        """A second near object inside the band keeps its reading: it is not behind the first one."""
        z = self.step(near=0.5, far=2.0, edge=12, width=16)
        z[:, 6] = 0.5  # as near as the object on the right
        m = self.mask(z, cap=30)
        self.assertFalse(m[:, 6].any())
        self.assertTrue(m[:, 7:12].all())

    def test_works_on_a_batch_and_does_not_modify_the_input(self):
        z = np.stack([self.step(), self.step(near=0.5, far=2.0, edge=12, width=16)[:, :10]])
        before = z.copy()
        m = dm.occlusion_shadow_mask(z, self.FX, self.B, 30)
        self.assertEqual(m.shape, z.shape)
        np.testing.assert_array_equal(z, before)

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            dm.occlusion_shadow_mask(self.step(), self.FX, self.B, -1)


class DropoutProbabilityTests(unittest.TestCase):
    def test_follows_the_power_law_in_depth(self):
        z = np.array([[0.5, 1.0, 1.5, 1.8]])
        np.testing.assert_allclose(dm.dropout_probability(z, 0.12, 2.9), 0.12 * z**2.9)

    def test_is_the_stated_fraction_at_one_metre(self):
        self.assertAlmostEqual(float(dm.dropout_probability(np.array([1.0]), 0.12, 2.9)[0]), 0.12)

    def test_rises_with_distance(self):
        z = np.linspace(0.3, 2.0, 30)
        p = dm.dropout_probability(z, 0.1, 2.5)
        self.assertTrue((np.diff(p) > 0).all())

    def test_is_clamped_to_a_probability(self):
        p = dm.dropout_probability(np.array([0.01, 1.0, 5.0]), 0.5, 3.0)
        self.assertTrue(((p >= 0.0) & (p <= 1.0)).all())
        self.assertEqual(float(p[2]), 1.0)

    def test_a_pixel_with_no_reading_has_no_dropout_to_apply(self):
        p = dm.dropout_probability(np.array([0.0, np.nan, 1.0]), 0.2, 2.0)
        self.assertEqual(float(p[0]), 0.0)
        self.assertEqual(float(p[1]), 0.0)

    def test_scale_multiplies_the_probability_before_the_clamp(self):
        z = np.full((1, 1, 1), 1.0)
        np.testing.assert_allclose(dm.dropout_probability(z, 0.1, 2.0, scale=3.0), 0.3)
        self.assertEqual(float(dm.dropout_probability(z, 0.5, 2.0, scale=5.0)[0, 0, 0]), 1.0)

    def test_scale_can_differ_per_env(self):
        z = np.full((3, 4, 5), 1.0)
        p = dm.dropout_probability(z, 0.1, 2.0, scale=np.array([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(p[:, 0, 0], [0.0, 0.1, 0.2])

    def test_rejects_bad_settings(self):
        for kwargs in ({"dropout_1m": -0.1, "dropout_exp": 1.0}, {"dropout_1m": 1.5, "dropout_exp": 1.0},
                       {"dropout_1m": 0.1, "dropout_exp": -1.0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                dm.dropout_probability(np.ones((2, 2)), **kwargs)
        with self.assertRaises(ValueError):
            dm.dropout_probability(np.ones((2, 2)), 0.1, 1.0, scale=-1.0)


class SpeckleTests(unittest.TestCase):
    def test_fraction_equals_the_probability(self):
        for p in (0.01, 0.1, 0.5):
            hole = dm.speckle_mask(np.full((200, 40, 60), p), np.random.default_rng(0))
            self.assertAlmostEqual(float(hole.mean()), p, delta=0.004)

    def test_zero_never_drops_and_one_always_does(self):
        rng = np.random.default_rng(0)
        self.assertFalse(dm.speckle_mask(np.zeros((5, 8, 9)), rng).any())
        self.assertTrue(dm.speckle_mask(np.ones((5, 8, 9)), rng).all())

    def test_holes_are_isolated_pixels(self):
        hole = dm.speckle_mask(np.full((40, 40, 60), 0.02), np.random.default_rng(2))
        both = (hole[..., :, :-1] & hole[..., :, 1:]).mean()
        self.assertLess(float(both), 0.02 * 0.02 * 2)  # two neighbours are no likelier than chance

    def test_the_probability_can_vary_across_the_image(self):
        p = np.zeros((300, 20, 30))
        p[..., :, 15:] = 0.3
        hole = dm.speckle_mask(p, np.random.default_rng(3))
        self.assertFalse(hole[..., :15].any())
        self.assertAlmostEqual(float(hole[..., 15:].mean()), 0.3, delta=0.01)

    def test_same_seed_same_pattern(self):
        a = dm.speckle_mask(np.full((3, 10, 12), 0.3), np.random.default_rng(5))
        b = dm.speckle_mask(np.full((3, 10, 12), 0.3), np.random.default_rng(5))
        np.testing.assert_array_equal(a, b)


class SmoothNoiseTests(unittest.TestCase):
    def test_every_pixel_has_unit_spread_including_the_edges(self):
        x = dm.smooth_noise((4000, 20, 30), 1.4, np.random.default_rng(0))
        std = x.std(axis=0)
        for r, c in ((0, 0), (0, 29), (19, 0), (10, 15), (19, 29)):
            self.assertAlmostEqual(float(std[r, c]), 1.0, delta=0.06, msg=f"pixel {(r, c)}")

    def test_neighbours_are_correlated_as_a_gaussian_blur_says(self):
        sigma = 1.4
        x = dm.smooth_noise((3000, 24, 36), sigma, np.random.default_rng(1))
        for lag in (1, 2, 4):
            corr = float((x[..., :, :-lag] * x[..., :, lag:]).mean())
            self.assertAlmostEqual(corr, float(np.exp(-(lag**2) / (4 * sigma**2))), delta=0.04, msg=f"lag {lag}")

    def test_it_is_smooth_in_both_directions(self):
        x = dm.smooth_noise((2000, 24, 36), 1.4, np.random.default_rng(2))
        across = float((x[..., :-1, :] * x[..., 1:, :]).mean())
        self.assertGreater(across, 0.7)

    def test_zero_correlation_is_independent_noise(self):
        x = dm.smooth_noise((2000, 12, 16), 0.0, np.random.default_rng(3))
        self.assertAlmostEqual(float(x.std()), 1.0, delta=0.02)
        self.assertAlmostEqual(float((x[..., :-1] * x[..., 1:]).mean()), 0.0, delta=0.03)

    def test_same_seed_same_noise_and_a_negative_sigma_is_refused(self):
        a = dm.smooth_noise((3, 10, 12), 1.0, np.random.default_rng(5))
        np.testing.assert_array_equal(a, dm.smooth_noise((3, 10, 12), 1.0, np.random.default_rng(5)))
        with self.assertRaises(ValueError):
            dm.smooth_noise((3, 10, 12), -1.0, np.random.default_rng(0))


class DeadPatchTests(unittest.TestCase):
    def masks(self, n=300, h=60, w=106, seed=0, **kw):
        rng = np.random.default_rng(seed)
        return np.stack([dm.dead_patch_mask(h, w, rng, **kw) for _ in range(n)])

    def test_each_image_covers_a_part_of_the_image_within_the_limits(self):
        cover = self.masks().mean(axis=(1, 2))
        self.assertGreater(float(cover.min()), 0.015)
        self.assertLess(float(cover.max()), 0.40)
        self.assertGreater(float(cover.mean()), 0.08)
        self.assertLess(float(cover.mean()), 0.25)

    def test_the_requested_coverage_band_is_followed(self):
        small = self.masks(coverage=(0.02, 0.05)).mean()
        big = self.masks(coverage=(0.25, 0.35)).mean()
        self.assertLess(float(small), 0.08)
        self.assertGreater(float(big), 0.15)

    def test_patches_are_few_and_solid_not_speckle(self):
        from scipy import ndimage

        counts = []
        for m in self.masks(n=60):
            _, n = ndimage.label(m)
            counts.append(n)
        self.assertLessEqual(max(counts), 6)
        self.assertGreaterEqual(min(counts), 1)

    def test_they_lie_mostly_at_the_image_border(self):
        m = self.masks(n=400)
        h, w = m.shape[1:]
        ring = np.zeros((h, w), bool)
        ring[: h // 10] = ring[-(h // 10):] = True
        ring[:, : w // 10] = ring[:, -(w // 10):] = True
        centre = np.zeros((h, w), bool)
        centre[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
        self.assertGreater(float(m[:, ring].mean()), 1.3 * float(m[:, centre].mean()))

    def test_outlines_are_irregular_not_ellipses(self):
        m = self.masks(n=1, seed=4, coverage=(0.2, 0.2), n_patches=(1, 1))[0]
        ys, xs = np.nonzero(m)
        ellipse_area = np.pi * (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1) / 4
        self.assertNotAlmostEqual(float(m.sum()) / ellipse_area, 1.0, delta=0.02)

    def test_same_seed_same_patches_and_bad_settings_are_refused(self):
        np.testing.assert_array_equal(self.masks(n=3, seed=9), self.masks(n=3, seed=9))
        rng = np.random.default_rng(0)
        for kw in ({"coverage": (0.3, 0.1)}, {"coverage": (-0.1, 0.2)}, {"coverage": (0.1, 1.5)}, {"n_patches": (0, 2)},
                   {"n_patches": (3, 1)}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                dm.dead_patch_mask(60, 106, rng, **kw)


class OcclusionTests(unittest.TestCase):
    FXI, BASE = 53.0, 0.05  # the 480-wide lens scaled to a 106-wide image

    def test_band_is_exactly_disparity_plus_margin(self):
        z = np.full((4, 106), 1.0)
        mask = dm.occlusion_mask(z, self.FXI, self.BASE, 1.3)
        band = self.FXI * self.BASE / 1.0 + 1.3  # 3.95 px: columns 0..3
        want = np.arange(106)[None, :] < band
        np.testing.assert_array_equal(mask, np.broadcast_to(want, z.shape))
        self.assertEqual(int(mask[0].sum()), 4)

    def test_band_is_wider_for_nearer_surfaces(self):
        near = dm.occlusion_mask(np.full((1, 106), 0.4), self.FXI, self.BASE, 1.3)[0].sum()
        far = dm.occlusion_mask(np.full((1, 106), 2.0), self.FXI, self.BASE, 1.3)[0].sum()
        self.assertGreater(near, far)
        self.assertEqual(int(near), 8)  # 53*0.05/0.4 = 6.6 + 1.3 = 7.9
        self.assertEqual(int(far), 3)  # 1.3 + 1.3 = 2.6

    def test_depends_on_each_pixels_own_depth(self):
        z = np.full((2, 106), 1.0)
        z[1] = 0.4
        mask = dm.occlusion_mask(z, self.FXI, self.BASE, 1.3)
        self.assertEqual(int(mask[0].sum()), 4)
        self.assertEqual(int(mask[1].sum()), 8)

    def test_pixels_with_no_reading_are_not_marked(self):
        z = np.zeros((1, 10))
        self.assertFalse(dm.occlusion_mask(z, self.FXI, self.BASE, 1.3).any())

    def test_batches(self):
        z = np.full((3, 5, 106), 1.0)
        self.assertEqual(dm.occlusion_mask(z, self.FXI, self.BASE, 1.3).shape, (3, 5, 106))

    def test_zero_margin_is_just_the_disparity(self):
        mask = dm.occlusion_mask(np.full((1, 106), 1.0), self.FXI, self.BASE, 0.0)
        self.assertEqual(int(mask[0].sum()), 3)  # 2.65 px

    def test_a_column_exactly_at_the_band_edge_is_visible(self):
        """fx_image * B / z = 5.0 exactly: columns 0..4 cannot be matched, column 5 can."""
        mask = dm.occlusion_mask(np.full((1, 12), 1.0), 50.0, 0.1, 0.0)
        self.assertEqual(mask[0].tolist(), [True] * 5 + [False] * 7)

    def test_rejects_a_negative_margin(self):
        with self.assertRaises(ValueError):
            dm.occlusion_mask(np.ones((1, 4)), self.FXI, self.BASE, -1.0)


class ResizeTests(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(dm.resize_nearest(np.ones((270, 480)), 60, 106).shape, (60, 106))

    def test_never_invents_a_value_between_a_hole_and_a_surface(self):
        z = np.ones((20, 20))
        z[:, 10:] = 0.0
        out = dm.resize_nearest(z, 7, 7)
        self.assertEqual(set(np.unique(out)), {0.0, 1.0})

    def test_identity_size_is_a_copy(self):
        z = np.arange(12.0).reshape(3, 4)
        out = dm.resize_nearest(z, 3, 4)
        np.testing.assert_array_equal(out, z)
        out[0, 0] = -1
        self.assertEqual(z[0, 0], 0.0)

    def test_downsample_picks_the_centre_sample(self):
        z = np.arange(16.0).reshape(4, 4)
        np.testing.assert_array_equal(dm.resize_nearest(z, 2, 2), z[[1, 3]][:, [1, 3]])


if __name__ == "__main__":
    unittest.main()
