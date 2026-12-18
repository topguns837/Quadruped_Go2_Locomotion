# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The whole sensor-noise pipeline (depth_math.apply_sensor_noise) measured over many frames of synthetic scenes.

numpy only:  python3 -m pytest src/common/tests/test_depth_noise_stats.py
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depth_math as dm  # noqa: E402

FX = 446.8
# sensor_width=848 keeps FX (nominal 848-wide lens) as the sensor's focal length; occlusion is off unless a test asks.
PARAMS = dict(
    fx=FX, baseline_m=0.05, disparity_px=0.08, subpixel_steps=8, dropout_1m=0.02, dropout_exp=0.0,
    noise_corr_px=0.0, occlusion_margin_px=None, shadow_max_width_px=20, near=0.28, far=2.0, sensor_width=848,
)
NO_HOLES = {"dropout_1m": 0.0, "shadow_max_width_px": 0}


def run(scene, frames, seed=0, **overrides):
    rng = np.random.default_rng(seed)
    p = {**PARAMS, **overrides}
    return np.stack([dm.apply_sensor_noise(scene, rng=rng, **p) for _ in range(frames)])


class NoiseOffTests(unittest.TestCase):
    def test_no_noise_no_holes_returns_the_clean_image_inside_the_range(self):
        scene = np.random.default_rng(3).uniform(0.4, 1.9, (10, 12))
        out = dm.apply_sensor_noise(
            scene, rng=np.random.default_rng(0),
            **{**PARAMS, "disparity_px": 0.0, "subpixel_steps": 0, "dropout_1m": 0.0, "shadow_max_width_px": 0},
        )
        np.testing.assert_allclose(out, scene)

    def test_out_of_range_pixels_are_no_reading_even_without_noise(self):
        scene = np.array([[0.1, 1.0, 3.0]])
        out = dm.apply_sensor_noise(
            scene, rng=np.random.default_rng(0),
            **{**PARAMS, "disparity_px": 0.0, "subpixel_steps": 0, "dropout_1m": 0.0, "shadow_max_width_px": 0},
        )
        np.testing.assert_array_equal(out, [[0.0, 1.0, 0.0]])


class AxialNoiseTests(unittest.TestCase):
    def measured_sigma(self, z):
        scene = np.full((20, 20), z)
        out = run(scene, 200, dropout_1m=0.0, shadow_max_width_px=0, subpixel_steps=0)
        return float(out[out > 0].std())  # a pixel pushed outside the range is a hole, not a measurement

    def test_sigma_matches_the_formula_at_several_distances(self):
        for z in (0.5, 1.0, 1.5, 1.8):
            want = float(dm.axial_sigma(z, 0.08, FX, 0.05))
            self.assertAlmostEqual(self.measured_sigma(z), want, delta=0.15 * want, msg=f"z={z}")

    def test_sigma_grows_with_distance_squared(self):
        self.assertAlmostEqual(self.measured_sigma(1.4) / self.measured_sigma(0.7), 4.0, delta=0.5)

    def test_noise_is_zero_mean_to_first_order(self):
        out = run(np.full((20, 20), 1.0), 200, dropout_1m=0.0, shadow_max_width_px=0, subpixel_steps=0)
        self.assertAlmostEqual(float(out.mean()), 1.0, delta=0.002)

    def test_each_frame_is_different(self):
        out = run(np.full((10, 10), 1.0), 2, dropout_1m=0.0, shadow_max_width_px=0)
        self.assertFalse(np.array_equal(out[0], out[1]))

    def test_same_seed_same_frames(self):
        a = run(np.full((10, 10), 1.0), 3, seed=7)
        b = run(np.full((10, 10), 1.0), 3, seed=7)
        np.testing.assert_array_equal(a, b)


class SmoothNoiseTests(unittest.TestCase):
    """Real stereo depth error is blotchy: it keeps its size but neighbouring pixels err together."""

    def floor(self, corr):
        return run(np.full((40, 60), 1.5), 300, subpixel_steps=0, **NO_HOLES, noise_corr_px=corr)

    def test_the_spread_is_the_same_with_or_without_correlation(self):
        sigma = float(dm.axial_sigma(1.5, 0.08, FX, 0.05))
        for corr in (0.0, 1.4):
            out = self.floor(corr)
            self.assertAlmostEqual(float(out.std()), sigma, delta=0.06 * sigma, msg=f"corr {corr}")

    def test_neighbouring_pixels_err_together_when_correlated(self):
        def lag1(corr):
            e = self.floor(corr) - 1.5
            return float((e[..., :-1] * e[..., 1:]).mean() / e.var())

        self.assertAlmostEqual(lag1(0.0), 0.0, delta=0.03)
        self.assertGreater(lag1(1.4), 0.8)

    def test_the_edge_of_the_image_is_as_noisy_as_the_middle(self):
        e = self.floor(1.4) - 1.5
        std = e.std(axis=0)
        self.assertAlmostEqual(float(std[0, 0]), float(std[20, 30]), delta=0.2 * float(std[20, 30]))


class QuantizationTests(unittest.TestCase):
    def test_far_depth_stair_steps(self):
        scene = np.linspace(1.5, 1.6, 400).reshape(1, 400)
        out = dm.apply_sensor_noise(
            scene, rng=np.random.default_rng(0),
            **{**PARAMS, "disparity_px": 0.0, "dropout_1m": 0.0, "shadow_max_width_px": 0},
        )
        levels = np.unique(np.round(out, 7))
        self.assertLess(len(levels), 20)
        self.assertGreater(len(levels), 3)

    def test_the_step_between_levels_matches_the_disparity_step(self):
        scene = np.linspace(1.5, 1.6, 2000).reshape(1, 2000)
        out = dm.apply_sensor_noise(
            scene, rng=np.random.default_rng(0),
            **{**PARAMS, "disparity_px": 0.0, "dropout_1m": 0.0, "shadow_max_width_px": 0},
        )
        d = np.unique(np.round(dm.disparity_from_depth(out, FX, 0.05), 6))
        np.testing.assert_allclose(np.diff(d), 1 / 8, atol=1e-5)


class HoleTests(unittest.TestCase):
    def test_flat_dropout_fraction_matches_the_setting(self):
        out = run(np.full((30, 30), 1.0), 100, disparity_px=0.0, subpixel_steps=0, shadow_max_width_px=0, dropout_1m=0.05)
        self.assertAlmostEqual(float((out == 0).mean()), 0.05, delta=0.005)

    def test_speckle_holes_are_isolated_pixels(self):
        out = run(np.full((60, 106), 1.0), 60, disparity_px=0.0, subpixel_steps=0, shadow_max_width_px=0, dropout_1m=0.03)
        hole = out == 0
        right = (hole[:, :, :-1] & hole[:, :, 1:]).sum() / max(hole[:, :, :-1].sum(), 1)
        self.assertLess(float(right), 0.08)  # a hole's neighbour is a hole about as often as anywhere (3%)

    def test_a_dead_mask_removes_exactly_those_pixels(self):
        scene = np.full((12, 16), 1.0)
        mask = np.zeros((12, 16), bool)
        mask[3:7, 5:11] = True
        out = dm.apply_sensor_noise(scene, rng=np.random.default_rng(0), dead_mask=mask,
                                    **{**PARAMS, **NO_HOLES, "disparity_px": 0.0, "subpixel_steps": 0})
        np.testing.assert_array_equal(out == 0, mask)
        np.testing.assert_allclose(out[~mask], 1.0)

    def test_a_dead_mask_can_be_one_per_env(self):
        batch = np.full((2, 8, 8), 1.0)
        mask = np.zeros((2, 8, 8), bool)
        mask[1, :, :4] = True
        out = dm.apply_sensor_noise(batch, rng=np.random.default_rng(0), dead_mask=mask,
                                    **{**PARAMS, **NO_HOLES, "disparity_px": 0.0, "subpixel_steps": 0})
        self.assertFalse((out[0] == 0).any())
        np.testing.assert_array_equal(out[1] == 0, mask[1])

    def test_a_dead_mask_of_the_wrong_shape_is_refused(self):
        with self.assertRaises(ValueError):
            dm.apply_sensor_noise(np.full((8, 8), 1.0), rng=np.random.default_rng(0), dead_mask=np.zeros((4, 4), bool), **PARAMS)

    def test_holes_cluster_in_the_shadow_beside_a_near_object(self):
        """A near object on the right of a far wall: the wall pixels just left of its edge are hidden from the right imager."""
        scene = np.full((20, 40), 1.8)
        scene[:, 25:] = 1.0  # sensor_width=40 below, so fx is the image's own: disparity 22.3 vs 12.4 px -> a 10 px band
        out = run(scene, 20, disparity_px=0.0, subpixel_steps=0, dropout_1m=0.0, shadow_max_width_px=30, sensor_width=40)
        hole_rate = (out == 0).mean(axis=(0, 1))  # per column
        np.testing.assert_array_equal(hole_rate[15:25], 1.0)
        self.assertEqual(float(hole_rate[:15].max()), 0.0)
        self.assertEqual(float(hole_rate[25:].max()), 0.0)  # the near object itself keeps its reading

    def test_a_flat_floor_casts_no_shadow(self):
        rows = np.linspace(0.4, 2.0, 60)[:, None] * np.ones((1, 106))
        out = run(rows, 5, disparity_px=0.0, subpixel_steps=0, dropout_1m=0.0, shadow_max_width_px=20)
        self.assertFalse((out[np.broadcast_to(rows <= 2.0, out.shape)] == 0).any())

    def test_batches_are_handled_frame_by_frame(self):
        batch = np.stack([np.full((8, 8), 1.0), np.full((8, 8), 1.5)])
        out = dm.apply_sensor_noise(batch, rng=np.random.default_rng(0), **{**PARAMS, "dropout_1m": 0.0})
        self.assertEqual(out.shape, (2, 8, 8))
        self.assertLess(abs(float(out[1].mean()) - 1.5), 0.05)


class FloorDropoutTests(unittest.TestCase):
    """The real floor: dropout rises steeply with distance, so far rows lose pixels and near rows hardly any."""

    def floor(self):
        return np.linspace(0.4, 2.0, 60)[:, None] * np.ones((1, 106))

    def test_per_distance_fraction_tracks_the_power_law(self):
        rows = self.floor()
        out = run(rows, 200, disparity_px=0.0, subpixel_steps=0, shadow_max_width_px=0, dropout_1m=0.12, dropout_exp=2.9,
                  )
        hole = (out == 0).mean(axis=(0, 2))  # per row
        z = rows[:, 0]
        want = np.clip(0.12 * z**2.9, 0, 1)
        for lo, hi in ((0.6, 0.9), (0.9, 1.2), (1.2, 1.5), (1.5, 1.8)):
            sel = (z >= lo) & (z < hi)
            self.assertAlmostEqual(float(hole[sel].mean()), float(want[sel].mean()), delta=0.04, msg=f"{lo}-{hi} m")

    def test_far_rows_lose_far_more_than_near_rows(self):
        out = run(self.floor(), 100, disparity_px=0.0, subpixel_steps=0, shadow_max_width_px=0, dropout_1m=0.12,
                  dropout_exp=2.9)
        hole = (out == 0).mean(axis=(0, 2))
        self.assertGreater(hole[-5:].mean(), 5 * max(hole[:5].mean(), 0.01))

    def test_scale_multiplies_the_hole_fraction(self):
        kw = dict(disparity_px=0.0, subpixel_steps=0, shadow_max_width_px=0, dropout_1m=0.1, dropout_exp=0.0)
        scene = np.full((30, 30), 1.0)
        base = float((run(scene, 60, **kw) == 0).mean())
        rng = np.random.default_rng(0)
        doubled = np.stack([dm.apply_sensor_noise(scene, rng=rng, dropout_scale=2.0, **{**PARAMS, **kw}) for _ in range(60)])
        self.assertAlmostEqual(float((doubled == 0).mean()), 2 * base, delta=0.02)

    def test_scale_can_differ_per_env(self):
        kw = {**PARAMS, "disparity_px": 0.0, "subpixel_steps": 0, "shadow_max_width_px": 0, "dropout_1m": 0.1,
              "dropout_exp": 0.0}
        batch = np.full((3, 60, 60), 1.0)
        out = np.stack([dm.apply_sensor_noise(batch, rng=np.random.default_rng(i), dropout_scale=np.array([0.0, 1.0, 3.0]),
                                              **kw) for i in range(30)])
        frac = (out == 0).mean(axis=(0, 2, 3))
        self.assertEqual(float(frac[0]), 0.0)
        self.assertAlmostEqual(float(frac[1]), 0.1, delta=0.02)
        self.assertAlmostEqual(float(frac[2]), 0.3, delta=0.03)

    def test_dropout_uses_the_noisy_depth_so_the_scale_follows_what_the_sensor_reports(self):
        self.assertEqual(float((run(np.full((10, 10), 1.0), 3, **NO_HOLES, dropout_exp=5.0, disparity_px=0.0) == 0).mean()), 0.0)


class OcclusionBandTests(unittest.TestCase):
    """The strip at the left edge the right imager cannot see."""

    def occluded(self, z, margin=1.3, width=106, sensor_width=480, fx=240.121826, B=0.049968):
        out = run(np.full((6, width), z), 1, disparity_px=0.0, subpixel_steps=0, dropout_1m=0.0, shadow_max_width_px=0,
                  occlusion_margin_px=margin, fx=fx, baseline_m=B, sensor_width=sensor_width)
        return (out[0, 0] == 0)

    def test_band_width_matches_the_physics_at_the_policy_resolution(self):
        fx_image = 240.121826 * 106 / 480  # 53.0 px
        for z in (0.45, 0.7, 1.0, 1.9):
            band = fx_image * 0.049968 / z + 1.3
            want = int(np.ceil(band))  # columns 0..ceil(band)-1
            self.assertEqual(int(self.occluded(z).sum()), want, msg=f"z={z}")

    def test_the_band_is_a_prefix_of_columns(self):
        hole = self.occluded(0.7)
        n = int(hole.sum())
        self.assertTrue(hole[:n].all() and not hole[n:].any())

    def test_a_wider_sensor_image_scales_the_band_down(self):
        self.assertGreater(int(self.occluded(0.7, width=212).sum()), int(self.occluded(0.7, width=106).sum()))

    def test_none_turns_it_off(self):
        self.assertEqual(int(self.occluded(0.7, margin=None).sum()), 0)

    def test_surfaces_outside_the_range_stay_no_reading_with_or_without_it(self):
        out = run(np.array([[3.0, 3.0]]), 1, disparity_px=0.0, subpixel_steps=0, **NO_HOLES, occlusion_margin_px=1.3)
        self.assertTrue((out == 0).all())


class ParameterValidationTests(unittest.TestCase):
    def test_bad_fractions_are_refused(self):
        for key, bad in (("dropout_1m", 1.5), ("dropout_1m", -0.1), ("shadow_max_width_px", -1), ("noise_corr_px", -1.0),
                         ("dropout_exp", -1.0), ("occlusion_margin_px", -1.0), ("sensor_width", 0)):
            with self.assertRaises(ValueError, msg=key):
                dm.apply_sensor_noise(np.ones((3, 3)), rng=np.random.default_rng(0), **{**PARAMS, key: bad})

    def test_far_must_exceed_near(self):
        with self.assertRaises(ValueError):
            dm.apply_sensor_noise(np.ones((3, 3)), rng=np.random.default_rng(0), **{**PARAMS, "near": 2.0, "far": 1.0})


if __name__ == "__main__":
    unittest.main()
