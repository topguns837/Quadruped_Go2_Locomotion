# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""depth_fit: recover the noise parameters of depth_math from depth images, tested on images made with known parameters.

numpy only:  python3 -m pytest src/common/tests/test_depth_fit.py
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import depth_fit as df  # noqa: E402
import depth_math as dm  # noqa: E402
import sensor_config as sc  # noqa: E402

W, H = 480, 270
INTR = sc.load_sensor("d435_front")["intrinsics"]
FX, FY, CX, CY = INTR["fx"], INTR["fy"], INTR["cx"], INTR["cy"]
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
B = 0.05
CLEAN = dict(fx=FX, baseline_m=B, near=0.2, far=20.0, shadow_max_width_px=0, dropout_1m=0.0, dropout_exp=0.0, noise_corr_px=0.0,
             occlusion_margin_px=None, sensor_width=W)


def floor(height=0.46, pitch_deg=23.0, roll_deg=0.0, max_range=10.0):
    """z-depth of the plane z=0 seen from (0, 0, height) at the sensor's native size; 0 where no ray hits it."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([np.ones_like(u), -(u - CX) / FX, -(v - CY) / FY], axis=-1)
    down = (rays @ (ry @ rx).T)[..., 2]
    with np.errstate(divide="ignore"):
        depth = np.where(down < 0, -height / down, 0.0)
    return np.where(depth <= max_range, depth, 0.0)


def noisy(scene, seed, **kw):
    return dm.apply_sensor_noise(scene, rng=np.random.default_rng(seed), **{**CLEAN, "disparity_px": 0.0,
                                                                            "subpixel_steps": 0, **kw})


class PlaneFitTests(unittest.TestCase):
    def test_recovers_a_clean_plane(self):
        plane = df.fit_plane(floor(), K)
        z = df.plane_depth(plane, K, (H, W))
        ok = floor() > 0
        np.testing.assert_allclose(z[ok], floor()[ok], rtol=1e-3)
        self.assertGreater(plane.inlier_fraction, 0.95)

    def test_finds_the_floor_among_clutter(self):
        scene = floor()
        scene[:60, 100:300] = 1.2  # a vertical obstacle across the top of the image
        plane = df.fit_plane(scene, K)
        z = df.plane_depth(plane, K, (H, W))
        keep = floor() > 0
        keep[:60, 100:300] = False
        np.testing.assert_allclose(z[keep], floor()[keep], rtol=2e-3)

    def test_no_plane_in_noise_is_refused(self):
        junk = np.random.default_rng(0).uniform(0.3, 3.0, (H, W))
        with self.assertRaises(df.FitError):
            df.fit_plane(junk, K)


class AxialNoiseTests(unittest.TestCase):
    def fitted(self, s, frames=6, **kw):
        sigmas = []
        for seed in range(frames):
            scene = noisy(floor(), seed, disparity_px=s, **kw)
            sigmas.append(df.sigma_vs_depth_from_plane(scene, K))
        return df.fit_disparity_noise(df.merge_sigma_tables(sigmas), FX, B)

    def test_recovers_the_disparity_noise_from_a_floor(self):
        for s in (0.05, 0.1, 0.2):
            self.assertAlmostEqual(self.fitted(s), s, delta=0.15 * s, msg=f"s={s}")

    def test_noise_free_floor_gives_nothing_to_find(self):
        self.assertLess(self.fitted(0.0, frames=1), 0.005)

    def test_the_table_has_the_expected_depth_range(self):
        table = df.sigma_vs_depth_from_plane(noisy(floor(), 0, disparity_px=0.1), K)
        used = table["z"][table["n"] > 0]
        self.assertGreater(len(used), 5)
        self.assertGreater(used.min(), 0.3)
        self.assertLessEqual(used.max(), 4.0)  # z_max: error is only measured where it is small next to the distance

    def test_temporal_noise_of_a_static_wall(self):
        for s in (0.06, 0.12):
            wall = np.full((H, W), 1.5)
            frames = np.stack([noisy(wall, seed, disparity_px=s) for seed in range(60)])
            table = df.sigma_vs_depth_from_frames(frames)
            self.assertAlmostEqual(df.fit_disparity_noise(table, FX, B), s, delta=0.1 * s)

    def test_temporal_noise_needs_several_frames(self):
        with self.assertRaises(df.FitError):
            df.sigma_vs_depth_from_frames(np.ones((1, 4, 4)))


class QuantizationTests(unittest.TestCase):
    def far_frames(self, steps):
        z = np.linspace(2.0, 6.0, W * H).reshape(H, W)
        return [noisy(z, 0, subpixel_steps=steps)]

    def test_recovers_the_subpixel_step_count(self):
        for steps in (4, 8, 32):
            self.assertEqual(df.estimate_subpixel_steps(self.far_frames(steps), FX, B), steps, msg=f"steps={steps}")

    def test_unquantized_depth_has_no_steps(self):
        self.assertEqual(df.estimate_subpixel_steps(self.far_frames(0), FX, B), 0)

    def test_survives_millimetre_rounding_like_the_real_stream(self):
        frames = [np.round(f * 1000) / 1000 for f in self.far_frames(32)]
        self.assertEqual(df.estimate_subpixel_steps(frames, FX, B), 32)

    def test_a_flat_wall_does_not_look_quantized(self):
        """All its disparities sit in a narrow band, which a naive lattice test mistakes for steps of a whole pixel."""
        wall = np.stack([noisy(np.full((H, W), 2.0), seed, disparity_px=0.05) for seed in range(5)])
        self.assertEqual(df.estimate_subpixel_steps(wall, FX, B), 0)

    def test_a_wall_among_quantized_frames_does_not_hide_the_steps(self):
        wall = noisy(np.full((H, W), 2.0), 0, disparity_px=0.05, subpixel_steps=32)
        self.assertEqual(df.estimate_subpixel_steps([wall, *self.far_frames(32)], FX, B), 32)

    def test_too_little_far_depth_is_refused(self):
        with self.assertRaises(df.FitError):
            df.estimate_subpixel_steps([np.full((H, W), 0.5)], FX, B)


class FloorHoleFitTests(unittest.TestCase):
    """floor_hole_fit on a floor made by the model itself, at the sensor's native size, with known parameters: single-pixel
    dropout, plus (in most tests) the large dead areas a real recording has, which must NOT end up in the dropout curve."""

    B_REAL = 0.049968
    TRUE = dict(dropout_1m=0.02, dropout_exp=2.4, occlusion_margin_px=6.0)
    SCALE = 106 / W

    def native_frames(self, n=36, seed0=0, patches=(0.08, 0.2), **over):
        params = {**CLEAN, "baseline_m": self.B_REAL, "near": 0.1, "far": 12.0, "disparity_px": 0.08,
                  "subpixel_steps": 32, **self.TRUE, **over}
        frames = []
        for i in range(n):
            rng = np.random.default_rng(seed0 + i)
            scene = floor(height=0.5, pitch_deg=10.0 + 10.0 * i / max(n - 1, 1))  # the pose wanders, as a hand-held clip does
            dead = dm.dead_patch_mask(H, W, rng, coverage=patches, n_patches=(1, 2)) if patches else None
            frames.append(dm.apply_sensor_noise(scene, rng=rng, dead_mask=dead, **params))
        return np.stack(frames)

    def fit(self, frames, **kw):
        return df.floor_hole_fit(frames, K, near=0.28, far=2.0, image_size=(60, 106), baseline_m=self.B_REAL, **kw)

    @classmethod
    def setUpClass(cls):
        cls.frames = cls.native_frames(cls)
        cls.result = cls.fit(cls, cls.frames)

    def test_recovers_the_speckle_curve_with_large_dead_areas_in_the_frames(self):
        r = self.result
        self.assertAlmostEqual(r["dropout_1m"], 0.02, delta=0.007)
        self.assertAlmostEqual(r["dropout_exp"], 2.4, delta=0.6)

    def test_large_dead_areas_do_not_end_up_in_the_dropout_curve(self):
        """The mistake this guards: counting every missing pixel as random dropout. A real floor has a few large dead areas
        (a median 19% of the image) and almost no random dropout; folded into one curve they gave 10-30 times too much."""
        clean = self.fit(self.native_frames(n=36, patches=None))
        for key in ("dropout_1m", "dropout_exp"):
            self.assertAlmostEqual(self.result[key], clean[key], delta=0.007 if key == "dropout_1m" else 0.6, msg=key)
        self.assertLess(self.result["hole_fraction"], 0.05)  # the speckle share, not the 12-20% the dead areas cover

    def test_the_large_dead_areas_are_reported_on_their_own(self):
        r = self.result
        self.assertGreater(r["patch_frame_share"], 0.7)  # a patch can fall off the floor, onto the sky
        self.assertGreater(r["patch_coverage_median"], 0.03)
        self.assertLess(r["patch_coverage_median"], 0.45)
        none = self.fit(self.native_frames(n=24, patches=None))
        self.assertEqual(none["patch_frame_share"], 0.0)
        self.assertLess(none["patch_coverage_median"], 0.005)

    def test_the_fitted_curve_reproduces_the_measured_speckle_in_every_bin(self):
        bins = self.result["bins"]
        self.assertGreaterEqual(len(bins["z"]), 4)
        for z, real, model, n in zip(bins["z"], bins["real"], bins["model"], bins["n"], strict=True):
            self.assertGreater(n, 0)
            self.assertAlmostEqual(real, model, delta=0.012, msg=f"z={z:.2f}")
        self.assertEqual(len(bins["large"]), len(bins["z"]))

    def test_speckle_is_mostly_single_pixels_like_the_model(self):
        r = self.result
        self.assertGreater(r["single_px_share"], 0.7)
        self.assertAlmostEqual(r["model_single_px_share"], r["single_px_share"], delta=0.12)

    def test_recovers_the_left_strip_margin(self):
        r = self.result
        self.assertAlmostEqual(r["occlusion_margin_native_px"], 6.0, delta=0.3)  # not 6.5: the integer first column is unbiased
        self.assertAlmostEqual(r["occlusion_margin_px"], 6.0 * self.SCALE, delta=0.1)  # about 1.3 at 106 wide

    def test_a_near_bump_does_not_bend_the_far_curve(self):
        """Real floors lose many pixels very close (grazing, saturation): that bump is not a power law, so the fit
        leaves bins nearer than fit_min_z out and the far floor, which the policy relies on, keeps its curve."""
        rng = np.random.default_rng(5)
        frames = self.frames.copy()
        extra = (frames < 0.7) & (frames > 0) & (rng.random(frames.shape) < 0.15)
        frames[extra] = 0.0
        r = self.fit(frames)
        self.assertAlmostEqual(r["dropout_exp"], 2.4, delta=0.6)
        self.assertAlmostEqual(r["dropout_1m"], 0.02, delta=0.008)
        self.assertGreater(r["bins"]["real"][0], r["bins"]["model"][0] + 0.05)  # the bump is reported, not hidden

    def test_a_shadow_beside_an_object_is_not_counted_as_floor_dropout(self):
        """Holes that touch a depth edge are the shadow of a nearer object, not the floor: with no dropout at all, only a
        box casting a shadow, the dropout fit must stay near zero."""
        frames = []
        for i in range(24):
            scene = floor(height=0.5, pitch_deg=10.0 + 10.0 * i / 23)
            scene[110:200, 300:380] = np.where(scene[110:200, 300:380] > 0, 0.55, 0.0)  # a box nearer than the floor behind it
            frames.append(noisy(scene, i, shadow_max_width_px=40, occlusion_margin_px=6.0))
        frames = np.stack(frames)
        self.assertGreater(float((frames[0] == 0).mean()), 0.01)  # the shadow really is in the frames
        r = self.fit(frames)
        self.assertLess(r["hole_fraction"], 0.01)
        self.assertLess(r["dropout_1m"], 0.01)

    def test_the_strip_is_not_counted_as_dropout(self):
        """With no random dropout at all, only the strip: the dropout fit must come out near zero, not the strip's 6%."""
        r = self.fit(self.native_frames(n=24, dropout_1m=0.0, patches=None))
        self.assertLess(r["dropout_1m"], 0.005)

    def test_a_floor_without_holes_gives_zero_dropout(self):
        r = self.fit(self.native_frames(n=16, dropout_1m=0.0, occlusion_margin_px=None, patches=None))
        self.assertEqual((r["dropout_1m"], r["dropout_exp"]), (0.0, 0.0))

    def test_reports_how_many_frames_it_used(self):
        self.assertGreaterEqual(self.result["frames_used"], 30)

    def test_empty_or_planeless_frames_are_refused(self):
        with self.assertRaises(df.FitError):
            self.fit(np.zeros((6, H, W)))
        rng = np.random.default_rng(0)
        with self.assertRaises(df.FitError):
            self.fit(rng.uniform(0.3, 3.0, (6, H, W)))  # no surface at all

    def test_too_few_usable_frames_are_refused(self):
        with self.assertRaises(df.FitError):
            self.fit(self.frames[:2])


class NoiseCorrelationFitTests(unittest.TestCase):
    """fit_noise_correlation: how far apart two pixels' depth errors still agree, from the scatter about a fitted plane."""

    B_REAL = 0.049968

    def frames(self, corr_native, n=24):
        params = {**CLEAN, "baseline_m": self.B_REAL, "near": 0.1, "far": 12.0, "disparity_px": 0.08, "subpixel_steps": 32,
                  "noise_corr_px": corr_native, "occlusion_margin_px": 6.0}
        return np.stack([dm.apply_sensor_noise(floor(height=0.5, pitch_deg=12.0 + 8.0 * i / (n - 1)),
                                               rng=np.random.default_rng(i), **params) for i in range(n)])

    def fit(self, frames):
        return df.fit_noise_correlation(frames, K, baseline_m=self.B_REAL, image_size=(60, 106))

    def test_recovers_the_correlation_length_in_policy_pixels(self):
        for sigma in (1.0, 1.8):
            r = self.fit(self.frames(sigma / (106 / W)))  # generated at the sensor's size, so scale it
            self.assertAlmostEqual(r["noise_corr_px"], sigma, delta=0.35, msg=f"sigma={sigma}")

    def test_independent_noise_gives_a_correlation_near_zero(self):
        self.assertLess(self.fit(self.frames(0.0))["noise_corr_px"], 0.4)

    def test_reports_the_measured_and_the_modelled_autocorrelation(self):
        r = self.fit(self.frames(1.4 / (106 / W)))
        self.assertEqual(len(r["lags_native"]), len(r["real"]))
        self.assertEqual(len(r["lags_native"]), len(r["model"]))
        self.assertTrue(all(a >= b - 0.05 for a, b in zip(r["real"], r["real"][1:], strict=False)))  # falls with the lag

    def test_planeless_frames_are_refused(self):
        with self.assertRaises(df.FitError):
            self.fit(np.random.default_rng(0).uniform(0.3, 3.0, (6, H, W)))


class RangeTests(unittest.TestCase):
    def test_reports_the_depth_percentiles(self):
        d = np.stack([np.linspace(0.3, 10.0, W * H).reshape(H, W)])
        r = df.depth_range(d)
        self.assertAlmostEqual(r["min"], 0.3, delta=0.05)
        self.assertAlmostEqual(r["max"], 10.0, delta=0.05)

    def test_ignores_no_reading(self):
        d = np.zeros((2, 4, 4))
        d[:, 0, 0] = 1.0
        self.assertEqual(df.depth_range(d)["max"], 1.0)


if __name__ == "__main__":
    unittest.main()
